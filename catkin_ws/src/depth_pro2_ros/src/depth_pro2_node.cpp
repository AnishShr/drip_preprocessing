// depth_pro2_node: Depth Pro 2 (Apple) metric depth from one camera image topic, in ONNX Runtime's C++ library, ROS Noetic.
//
// The model is an ONNX file from export/export_onnx.py (this repository, run on the export laptop):
//   input  image          uint8 (1, H, W, 3) RGB, normalised inside the graph
//   output inverse_depth  float32 (1, H, W); depth [m] = fx / (W * inverse_depth)
//   a stream variant also takes its caches (zeros at the start) and returns them updated as <name>_out; they are fed
//   back with the next frame and stay on the GPU. Its metadata (depth_pro2.*) gives the model, H, W and the window.
//
// Subscribes  image (image_transport; ~transport raw | compressed), camera_info (once, at the start: fx, the size)
// Publishes   ~depth        32FC1, metres along the optical axis, the image's header; +inf beyond max_depth and the sky
//             ~camera_info  the input camera_info with that header, height less crop_bottom (K unchanged)
// Parameters  (private, every one required: config/depth_pro2.yaml + depth_pro2.launch)
//             model_file, device (cuda | cpu), transport, crop_bottom, max_depth, log_period
//
// It works on the newest frame and skips those that arrive while the model is busy (counted in the log).
//
//   depth_pro2_node --check <model.onnx> <cuda|cpu>   loads the model, runs two frames of zeros, prints; no ROS

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <onnxruntime_cxx_api.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>

#include <opencv2/core.hpp>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double>(b - a).count();
}

// One ONNX model from export_onnx.py, with a stream's caches between frames.
class DepthPro2
{
public:
    DepthPro2(const std::string &path, const std::string &device)
        : env_(ORT_LOGGING_LEVEL_WARNING, "depth_pro2"),
          cpu_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          caches_on_(device == "cuda" ? Ort::MemoryInfo("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault)
                                      : Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    {
        if (device != "cuda" && device != "cpu")
            throw std::runtime_error("device " + device + ": use cuda or cpu");
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (device == "cuda")
        {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            // the input size is fixed: cuDNN picks its algorithms once, on the first frame
            cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
            cuda.do_copy_in_default_stream = 1;
            options.AppendExecutionProvider_CUDA(cuda);
        }
        session_ = std::make_unique<Ort::Session>(env_, path.c_str(), options);

        Ort::AllocatorWithDefaultOptions alloc;
        Ort::ModelMetadata meta = session_->GetModelMetadata();
        auto lookup = [&](const char *key) {
            Ort::AllocatedStringPtr value = meta.LookupCustomMetadataMapAllocated(key, alloc);
            if (!value)
                throw std::runtime_error(path + ": no metadata " + key + ": not a model from export/export_onnx.py");
            return std::string(value.get());
        };
        model_ = lookup("depth_pro2.model");
        height_ = std::stoi(lookup("depth_pro2.height"));
        width_ = std::stoi(lookup("depth_pro2.width"));
        window_ = std::stoi(lookup("depth_pro2.window"));

        for (size_t i = 0; i < session_->GetInputCount(); ++i)
        {
            const std::string name = session_->GetInputNameAllocated(i, alloc).get();
            if (name == "image")
                continue;
            cache_names_.push_back(name);
            cache_shapes_.push_back(session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
        }
        reset();
    }

    // Zero caches: the start of a stream.
    void reset()
    {
        zeros_.clear();
        caches_.clear();
        for (const std::vector<int64_t> &shape : cache_shapes_)
        {
            size_t n = 1;
            for (int64_t d : shape)
                n *= static_cast<size_t>(d);
            zeros_.emplace_back(n, 0.f);
            caches_.push_back(
                Ort::Value::CreateTensor<float>(cpu_, zeros_.back().data(), n, shape.data(), shape.size()));
        }
    }

    // The inverse depth (height x width, CV_32F) of one RGB frame (height x width, CV_8UC3, continuous).
    cv::Mat infer(const cv::Mat &rgb)
    {
        if (rgb.rows != height_ || rgb.cols != width_ || rgb.type() != CV_8UC3 || !rgb.isContinuous())
            throw std::runtime_error("infer takes a continuous " + std::to_string(width_) + "x" +
                                     std::to_string(height_) + " RGB image");
        const std::array<int64_t, 4> shape{1, height_, width_, 3};
        Ort::Value image = Ort::Value::CreateTensor<uint8_t>(cpu_, const_cast<uint8_t *>(rgb.ptr<uint8_t>()),
                                                             rgb.total() * 3, shape.data(), shape.size());
        Ort::IoBinding binding(*session_);
        binding.BindInput("image", image);
        for (size_t k = 0; k < cache_names_.size(); ++k)
            binding.BindInput(cache_names_[k].c_str(), caches_[k]);
        binding.BindOutput("inverse_depth", cpu_);
        for (const std::string &name : cache_names_)
            binding.BindOutput((name + "_out").c_str(), caches_on_);
        session_->Run(Ort::RunOptions{nullptr}, binding);

        const std::vector<std::string> names = binding.GetOutputNames();
        std::vector<Ort::Value> values = binding.GetOutputValues();
        cv::Mat inverse;
        size_t updated = 0;
        for (size_t i = 0; i < names.size(); ++i)
        {
            if (names[i] == "inverse_depth")
            {
                inverse = cv::Mat(height_, width_, CV_32F, values[i].GetTensorMutableData<float>()).clone();
                continue;
            }
            const std::string cache = names[i].substr(0, names[i].size() - 4);  // <name>_out
            for (size_t k = 0; k < cache_names_.size(); ++k)
                if (cache_names_[k] == cache)
                {
                    caches_[k] = std::move(values[i]);
                    ++updated;
                }
        }
        if (inverse.empty() || updated != cache_names_.size())
            throw std::runtime_error("the model's outputs are not inverse_depth and <cache>_out for each cache input");
        zeros_.clear();  // from now on the caches are the model's outputs
        return inverse;
    }

    const std::string &model() const { return model_; }
    int height() const { return height_; }
    int width() const { return width_; }
    int window() const { return window_; }
    size_t caches() const { return cache_names_.size(); }
    double cache_megabytes() const
    {
        double n = 0;
        for (const std::vector<int64_t> &shape : cache_shapes_)
        {
            double m = 4;
            for (int64_t d : shape)
                m *= static_cast<double>(d);
            n += m;
        }
        return n / (1 << 20);
    }

private:
    Ort::Env env_;
    Ort::MemoryInfo cpu_;
    Ort::MemoryInfo caches_on_;  // where the caches the model returns are kept: the GPU with cuda
    std::unique_ptr<Ort::Session> session_;
    std::string model_;
    int height_ = 0, width_ = 0, window_ = 1;
    std::vector<std::string> cache_names_;
    std::vector<std::vector<int64_t>> cache_shapes_;
    std::vector<std::vector<float>> zeros_;
    std::vector<Ort::Value> caches_;
};

// The newest image; one not taken before the next arrives is dropped (counted).
class Latest
{
public:
    void put(const sensor_msgs::ImageConstPtr &msg)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (msg_)
                ++dropped_;
            msg_ = msg;
        }
        ready_.notify_one();
    }

    sensor_msgs::ImageConstPtr take(std::chrono::milliseconds timeout)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait_for(lock, timeout, [this] { return static_cast<bool>(msg_); });
        sensor_msgs::ImageConstPtr msg = msg_;
        msg_.reset();
        return msg;
    }

    int take_dropped()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const int n = dropped_;
        dropped_ = 0;
        return n;
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    sensor_msgs::ImageConstPtr msg_;
    int dropped_ = 0;
};

template <typename T>
T required(const ros::NodeHandle &pnh, const std::string &key)
{
    T value;
    if (!pnh.getParam(key, value))
        throw std::runtime_error("parameter " + pnh.resolveName(key) +
                                 " is not set (config/depth_pro2.yaml, launch/depth_pro2.launch)");
    return value;
}

void describe(const DepthPro2 &model)
{
    std::printf("%s, %dx%d, %s", model.model().c_str(), model.width(), model.height(),
                model.window() > 1 ? "stream" : "single frame");
    if (model.window() > 1)
        std::printf(" of %d frames (%zu caches, %.0f MB)", model.window(), model.caches(), model.cache_megabytes());
    std::printf("\n");
}

// --check: load, run two frames of zeros (the first includes the CUDA set-up), print.
int check(const std::string &path, const std::string &device)
{
    DepthPro2 model(path, device);
    describe(model);
    const cv::Mat zeros(model.height(), model.width(), CV_8UC3, cv::Scalar::all(0));
    for (int i = 0; i < 2; ++i)
    {
        const Clock::time_point start = Clock::now();
        model.infer(zeros);
        std::printf("%s frame on %s: %.0f ms\n", i == 0 ? "first (with set-up)" : "second", device.c_str(),
                    1e3 * seconds_between(start, Clock::now()));
    }
    return 0;
}

int run(int argc, char **argv)
{
    ros::init(argc, argv, "depth_pro2");
    ros::NodeHandle nh, pnh("~");
    const std::string model_file = required<std::string>(pnh, "model_file");
    const std::string device = required<std::string>(pnh, "device");
    const std::string transport = required<std::string>(pnh, "transport");
    const int crop_bottom = required<int>(pnh, "crop_bottom");
    const double max_depth = required<double>(pnh, "max_depth");
    const double log_period = required<double>(pnh, "log_period");
    if (transport != "raw" && transport != "compressed")
        throw std::runtime_error("transport " + transport + ": use raw or compressed");
    if (crop_bottom < 0 || max_depth <= 0 || log_period <= 0)
        throw std::runtime_error("crop_bottom must be >= 0, max_depth and log_period > 0");

    ROS_INFO("depth_pro2: loading %s on %s", model_file.c_str(), device.c_str());
    DepthPro2 model(model_file, device);
    ROS_INFO("depth_pro2: %s %dx%d, %s %d frame(s)", model.model().c_str(), model.width(), model.height(),
             model.window() > 1 ? "stream of" : "single", model.window());

    const std::string info_topic = nh.resolveName("camera_info");
    ROS_INFO("depth_pro2: waiting for %s", info_topic.c_str());
    const sensor_msgs::CameraInfoConstPtr info = ros::topic::waitForMessage<sensor_msgs::CameraInfo>(info_topic, nh);
    if (!info)
        return 0;  // shut down while waiting
    const int width = static_cast<int>(info->width);
    const int height = static_cast<int>(info->height) - crop_bottom;  // rows kept, from the top: K stays
    if (width != model.width() || height != model.height())
        throw std::runtime_error(info_topic + " is " + std::to_string(info->width) + "x" +
                                 std::to_string(info->height) + ", less crop_bottom " + std::to_string(crop_bottom) +
                                 " rows: " + std::to_string(width) + "x" + std::to_string(height) + "; " +
                                 model_file + " takes " + std::to_string(model.width()) + "x" +
                                 std::to_string(model.height()) +
                                 " (export another size: export/export.yaml height, width)");
    const double fx = info->K[0];
    sensor_msgs::CameraInfo info_out = *info;
    info_out.height = static_cast<uint32_t>(height);

    ros::Publisher pub_depth = pnh.advertise<sensor_msgs::Image>("depth", 1);
    ros::Publisher pub_info = pnh.advertise<sensor_msgs::CameraInfo>("camera_info", 1);
    Latest latest;
    image_transport::ImageTransport it(nh);
    image_transport::Subscriber sub = it.subscribe(
        "image", 1, &Latest::put, &latest, image_transport::TransportHints(transport, ros::TransportHints().tcpNoDelay()));
    ROS_INFO("depth_pro2: %s (%s) -> %s, fx %.1f px", sub.getTopic().c_str(), transport.c_str(),
             pnh.resolveName("depth").c_str(), fx);

    ros::AsyncSpinner spinner(1);  // the subscription's callbacks; inference runs here
    spinner.start();
    const float scale = static_cast<float>(fx / width);  // depth = fx / (width * inverse_depth)
    const float far = static_cast<float>(max_depth), inf = std::numeric_limits<float>::infinity();
    double busy = 0;
    int frames = 0;
    Clock::time_point last_log = Clock::now();
    while (ros::ok())
    {
        const sensor_msgs::ImageConstPtr msg = latest.take(std::chrono::milliseconds(500));
        if (!msg)
            continue;
        if (msg->width != info->width || msg->height != info->height)
        {
            ROS_FATAL("depth_pro2: image %ux%u but camera_info %ux%u: not the same camera stream", msg->width,
                      msg->height, info->width, info->height);
            ros::shutdown();
            break;
        }
        // rgb8, converted from mono8 (copied into three channels), bgr8, rgba8 ... by cv_bridge
        const cv_bridge::CvImageConstPtr rgb = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::RGB8);
        cv::Mat input = rgb->image.rowRange(0, height);
        if (!input.isContinuous())
            input = input.clone();

        const Clock::time_point start = Clock::now();
        const cv::Mat inverse = model.infer(input);
        busy += seconds_between(start, Clock::now());
        ++frames;

        cv::Mat depth(height, width, CV_32F);
        for (int y = 0; y < height; ++y)
        {
            const float *in = inverse.ptr<float>(y);
            float *out = depth.ptr<float>(y);
            for (int x = 0; x < width; ++x)
            {
                const float d = in[x] > 0.f ? scale / in[x] : inf;
                out[x] = d > far ? inf : d;
            }
        }
        pub_depth.publish(cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::TYPE_32FC1, depth).toImageMsg());
        info_out.header = msg->header;
        pub_info.publish(info_out);

        const Clock::time_point now = Clock::now();
        const double elapsed = seconds_between(last_log, now);
        if (elapsed >= log_period)
        {
            ROS_INFO("depth_pro2: %s %dx%d: %.0f ms/frame, %.1f Hz out, %d frames skipped", model.model().c_str(),
                     width, height, 1e3 * busy / frames, frames / elapsed, latest.take_dropped());
            busy = 0;
            frames = 0;
            last_log = now;
        }
    }
    spinner.stop();
    return 0;
}
}  // namespace

int main(int argc, char **argv)
{
    try
    {
        if (argc >= 2 && std::string(argv[1]) == "--check")
        {
            if (argc != 4)
            {
                std::fprintf(stderr, "usage: depth_pro2_node --check <model.onnx> <cuda|cpu>\n");
                return 2;
            }
            return check(argv[2], argv[3]);
        }
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "depth_pro2: %s\n", e.what());
        if (ros::isInitialized())
            ROS_FATAL("depth_pro2: %s", e.what());
        return 1;
    }
}
