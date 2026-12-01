// mono_depth_node: metric depth from one camera image topic with a monocular depth model (ONNX, ONNX Runtime's C++
// library on the GPU), ROS Noetic. Any model exported by export/export_onnx.py: Depth Pro 2, UniDepth, Depth Anything 3.
//
// The ONNX contract (export/export_onnx.py):
//   input   image        uint8 (1, H, W, 3) RGB
//   input   intrinsics   float32 (1, 3, 3), K of the image (only models that use the camera)
//   inputs  <caches>     a stream's state: zeros at the start, then the previous frame's <cache>_out (kept on the GPU)
//   output  depth        float32 (1, H, W): metres along the optical axis, or relative depth (mono_depth.metric = 0)
//   metadata mono_depth.*: model, height, width, metric, window
// A relative model's depth is scaled to metres from the floor: the camera's pose in ground_frame (TF) and the floor's
// height there give each floor pixel's true depth; the scale is the median ratio over the bottom rows of the image.
//
// Subscribes  image (image_transport; ~transport raw | compressed), camera_info (once, at the start: K, the size)
// Publishes   ~depth        32FC1, metres along the optical axis, the image's header (frame: the camera's optical
//                           frame); +inf beyond max_depth and the sky
//             ~camera_info  the input camera_info with that header, height less crop_bottom (K unchanged)
// Parameters  (private, every one required: config/mono_depth.yaml + launch/mono_depth.launch)
//             model_file, device (cuda | cpu), transport, crop_bottom, max_depth, log_period,
//             ground_frame, ground_z, ground_rows, ground_range, ground_min_samples, ground_smoothing
//
// It works on the newest frame and skips those that arrive while the model is busy (counted in the log).
//
//   mono_depth_node --check <model.onnx> <cuda|cpu>   loads the model, runs two frames, prints; no ROS

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/TransformStamped.h>
#include <image_transport/image_transport.h>
#include <onnxruntime_cxx_api.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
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

// One ONNX model from export/export_onnx.py, with a stream's caches between frames.
class DepthModel
{
public:
    DepthModel(const std::string &path, const std::string &device)
        : env_(ORT_LOGGING_LEVEL_WARNING, "mono_depth"),
          cpu_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          caches_on_(device == "cuda" ? Ort::MemoryInfo("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault)
                                      : Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
    {
        if (device != "cuda" && device != "cpu")
            throw std::runtime_error("device " + device + ": use cuda or cpu");
        if (!std::ifstream(path).good())
            throw std::runtime_error(path + " not found: download the model's folder from the cloud storage into "
                                            "models/ (README: Models)");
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
        model_ = lookup("mono_depth.model");
        height_ = std::stoi(lookup("mono_depth.height"));
        width_ = std::stoi(lookup("mono_depth.width"));
        metric_ = lookup("mono_depth.metric") == "1";
        window_ = std::stoi(lookup("mono_depth.window"));

        for (size_t i = 0; i < session_->GetInputCount(); ++i)
        {
            const std::string name = session_->GetInputNameAllocated(i, alloc).get();
            if (name == "image")
                continue;
            if (name == "intrinsics")
            {
                takes_intrinsics_ = true;
                continue;
            }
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

    // The depth (height x width, CV_32F) of one RGB frame (height x width, CV_8UC3, continuous) with camera matrix K
    // (row-major 3x3, the image's pixels).
    cv::Mat infer(const cv::Mat &rgb, const std::array<float, 9> &K)
    {
        if (rgb.rows != height_ || rgb.cols != width_ || rgb.type() != CV_8UC3 || !rgb.isContinuous())
            throw std::runtime_error("infer takes a continuous " + std::to_string(width_) + "x" +
                                     std::to_string(height_) + " RGB image");
        const std::array<int64_t, 4> image_shape{1, height_, width_, 3};
        const std::array<int64_t, 3> k_shape{1, 3, 3};
        std::array<float, 9> k = K;
        Ort::Value image = Ort::Value::CreateTensor<uint8_t>(cpu_, const_cast<uint8_t *>(rgb.ptr<uint8_t>()),
                                                             rgb.total() * 3, image_shape.data(), image_shape.size());
        Ort::Value intrinsics = Ort::Value::CreateTensor<float>(cpu_, k.data(), k.size(), k_shape.data(), 3);
        Ort::IoBinding binding(*session_);
        binding.BindInput("image", image);
        if (takes_intrinsics_)
            binding.BindInput("intrinsics", intrinsics);
        for (size_t k_ = 0; k_ < cache_names_.size(); ++k_)
            binding.BindInput(cache_names_[k_].c_str(), caches_[k_]);
        binding.BindOutput("depth", cpu_);
        for (const std::string &name : cache_names_)
            binding.BindOutput((name + "_out").c_str(), caches_on_);
        session_->Run(Ort::RunOptions{nullptr}, binding);

        const std::vector<std::string> names = binding.GetOutputNames();
        std::vector<Ort::Value> values = binding.GetOutputValues();
        cv::Mat depth;
        size_t updated = 0;
        for (size_t i = 0; i < names.size(); ++i)
        {
            if (names[i] == "depth")
            {
                depth = cv::Mat(height_, width_, CV_32F, values[i].GetTensorMutableData<float>()).clone();
                continue;
            }
            const std::string cache = names[i].substr(0, names[i].size() - 4);  // <name>_out
            for (size_t c = 0; c < cache_names_.size(); ++c)
                if (cache_names_[c] == cache)
                {
                    caches_[c] = std::move(values[i]);
                    ++updated;
                }
        }
        if (depth.empty() || updated != cache_names_.size())
            throw std::runtime_error("the model's outputs are not depth and <cache>_out for each cache input");
        zeros_.clear();  // from now on the caches are the model's outputs
        return depth;
    }

    const std::string &model() const { return model_; }
    int height() const { return height_; }
    int width() const { return width_; }
    int window() const { return window_; }
    bool metric() const { return metric_; }
    bool takes_intrinsics() const { return takes_intrinsics_; }
    size_t caches() const { return cache_names_.size(); }

private:
    Ort::Env env_;
    Ort::MemoryInfo cpu_;
    Ort::MemoryInfo caches_on_;  // where the caches the model returns are kept: the GPU with cuda
    std::unique_ptr<Ort::Session> session_;
    std::string model_;
    int height_ = 0, width_ = 0, window_ = 1;
    bool metric_ = true, takes_intrinsics_ = false;
    std::vector<std::string> cache_names_;
    std::vector<std::vector<int64_t>> cache_shapes_;
    std::vector<std::vector<float>> zeros_;
    std::vector<Ort::Value> caches_;
};

// The scale of a relative model's depth from the floor: each floor pixel's true depth along the optical axis follows
// from the camera's pose in ground_frame (a frame with a vertical z axis) and the floor's height ground_z there.
class GroundScale
{
public:
    struct Settings
    {
        std::string frame;
        double z = 0, rows = 0, near = 0, far = 0, smoothing = 1;
        int min_samples = 1;
    };

    explicit GroundScale(const Settings &s) : s_(s) {}

    // The scale for this frame (0: none yet). R, t: the optical frame's pose in ground_frame.
    double update(const cv::Mat &depth, const std::array<float, 9> &K, const tf2::Matrix3x3 &R, const tf2::Vector3 &t)
    {
        const double fx = K[0], fy = K[4], cx = K[2], cy = K[5];
        const int first = static_cast<int>(depth.rows * (1.0 - s_.rows));
        ratios_.clear();
        for (int v = first; v < depth.rows; v += 2)
        {
            const float *row = depth.ptr<float>(v);
            for (int u = 0; u < depth.cols; u += 2)
            {
                const tf2::Vector3 ray = R * tf2::Vector3((u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, 1.0);
                if (ray.z() > -1e-6 || !(row[u] > 0.f) || !std::isfinite(row[u]))
                    continue;
                const double z_true = (s_.z - t.z()) / ray.z();  // depth along the optical axis (the ray has z = 1)
                if (z_true < s_.near || z_true > s_.far)
                    continue;
                ratios_.push_back(z_true / row[u]);
            }
        }
        if (static_cast<int>(ratios_.size()) < s_.min_samples)
            return scale_;
        std::nth_element(ratios_.begin(), ratios_.begin() + ratios_.size() / 2, ratios_.end());
        const double median = ratios_[ratios_.size() / 2];
        scale_ = scale_ > 0 ? (1 - s_.smoothing) * scale_ + s_.smoothing * median : median;
        return scale_;
    }

    size_t samples() const { return ratios_.size(); }

private:
    Settings s_;
    double scale_ = 0;
    std::vector<double> ratios_;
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
                                 " is not set (config/mono_depth.yaml, launch/mono_depth.launch)");
    return value;
}

std::string describe(const DepthModel &model)
{
    std::string s = model.model() + ", " + std::to_string(model.width()) + "x" + std::to_string(model.height()) +
                    (model.metric() ? ", metric" : ", relative (scaled from the floor)") +
                    (model.takes_intrinsics() ? ", uses K" : "");
    if (model.window() > 1)
        s += ", stream of " + std::to_string(model.window()) + " frames (" + std::to_string(model.caches()) +
             " caches)";
    return s;
}

// --check: load, run two frames (the first includes the CUDA set-up), print.
int check(const std::string &path, const std::string &device)
{
    DepthModel model(path, device);
    std::printf("%s\n", describe(model).c_str());
    const cv::Mat gray(model.height(), model.width(), CV_8UC3, cv::Scalar::all(128));
    const std::array<float, 9> K{400.f, 0.f, model.width() / 2.f, 0.f, 400.f, model.height() / 2.f, 0.f, 0.f, 1.f};
    for (int i = 0; i < 2; ++i)
    {
        const Clock::time_point start = Clock::now();
        model.infer(gray, K);
        std::printf("%s frame on %s: %.0f ms\n", i == 0 ? "first (with set-up)" : "second", device.c_str(),
                    1e3 * seconds_between(start, Clock::now()));
    }
    return 0;
}

int run(int argc, char **argv)
{
    ros::init(argc, argv, "mono_depth");
    ros::NodeHandle nh, pnh("~");
    const std::string model_file = required<std::string>(pnh, "model_file");
    const std::string device = required<std::string>(pnh, "device");
    const std::string transport = required<std::string>(pnh, "transport");
    const int crop_bottom = required<int>(pnh, "crop_bottom");
    const double max_depth = required<double>(pnh, "max_depth");
    const double log_period = required<double>(pnh, "log_period");
    GroundScale::Settings gs;
    gs.frame = required<std::string>(pnh, "ground_frame");
    gs.z = required<double>(pnh, "ground_z");
    gs.rows = required<double>(pnh, "ground_rows");
    const std::vector<double> range = required<std::vector<double>>(pnh, "ground_range");
    gs.min_samples = required<int>(pnh, "ground_min_samples");
    gs.smoothing = required<double>(pnh, "ground_smoothing");
    if (transport != "raw" && transport != "compressed")
        throw std::runtime_error("transport " + transport + ": use raw or compressed");
    if (crop_bottom < 0 || max_depth <= 0 || log_period <= 0)
        throw std::runtime_error("crop_bottom must be >= 0, max_depth and log_period > 0");
    if (range.size() != 2 || gs.rows <= 0 || gs.rows > 1 || gs.smoothing <= 0 || gs.smoothing > 1)
        throw std::runtime_error("ground_range is [near, far], ground_rows in (0, 1], ground_smoothing in (0, 1]");
    gs.near = range[0];
    gs.far = range[1];

    ROS_INFO("mono_depth: loading %s on %s", model_file.c_str(), device.c_str());
    DepthModel model(model_file, device);
    ROS_INFO("mono_depth: %s", describe(model).c_str());

    const std::string info_topic = nh.resolveName("camera_info");
    ROS_INFO("mono_depth: waiting for %s", info_topic.c_str());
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
                                 std::to_string(model.height()) + " (export it at that size: export/export.yaml)");
    std::array<float, 9> K;
    for (int i = 0; i < 9; ++i)
        K[i] = static_cast<float>(info->K[i]);
    sensor_msgs::CameraInfo info_out = *info;
    info_out.height = static_cast<uint32_t>(height);

    // relative models: the camera's pose in ground_frame, from TF (looked up on the first frames, then kept)
    tf2_ros::Buffer tf_buffer;
    tf2_ros::TransformListener tf_listener(tf_buffer);
    GroundScale ground(gs);
    bool have_pose = false;
    tf2::Matrix3x3 R;
    tf2::Vector3 t;

    ros::Publisher pub_depth = pnh.advertise<sensor_msgs::Image>("depth", 1);
    ros::Publisher pub_info = pnh.advertise<sensor_msgs::CameraInfo>("camera_info", 1);
    Latest latest;
    image_transport::ImageTransport it(nh);
    image_transport::Subscriber sub = it.subscribe(
        "image", 1, &Latest::put, &latest, image_transport::TransportHints(transport, ros::TransportHints().tcpNoDelay()));
    ROS_INFO("mono_depth: %s (%s) -> %s", sub.getTopic().c_str(), transport.c_str(), pnh.resolveName("depth").c_str());

    ros::AsyncSpinner spinner(1);  // the subscription's and TF's callbacks; inference runs here
    spinner.start();
    const float far = static_cast<float>(max_depth), inf = std::numeric_limits<float>::infinity();
    double busy = 0, scale = 0;
    int frames = 0;
    Clock::time_point last_log = Clock::now();
    while (ros::ok())
    {
        const sensor_msgs::ImageConstPtr msg = latest.take(std::chrono::milliseconds(500));
        if (!msg)
            continue;
        if (msg->width != info->width || msg->height != info->height)
        {
            ROS_FATAL("mono_depth: image %ux%u but camera_info %ux%u: not the same camera stream", msg->width,
                      msg->height, info->width, info->height);
            ros::shutdown();
            break;
        }
        if (!model.metric() && !have_pose)
        {
            try
            {
                const geometry_msgs::TransformStamped tf =
                    tf_buffer.lookupTransform(gs.frame, msg->header.frame_id, ros::Time(0));
                const auto &q = tf.transform.rotation;
                R.setRotation(tf2::Quaternion(q.x, q.y, q.z, q.w));
                t = tf2::Vector3(tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z);
                have_pose = true;
                ROS_INFO("mono_depth: %s in %s: %.3f m above the floor (ground_z %.3f)", msg->header.frame_id.c_str(),
                         gs.frame.c_str(), t.z() - gs.z, gs.z);
            }
            catch (const tf2::TransformException &e)
            {
                ROS_WARN_THROTTLE(5, "mono_depth: no TF %s -> %s yet (the floor scale needs it): %s", gs.frame.c_str(),
                                  msg->header.frame_id.c_str(), e.what());
                continue;
            }
        }
        // rgb8, converted from mono8 (copied into three channels), bgr8, rgba8 ... by cv_bridge
        const cv_bridge::CvImageConstPtr rgb = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::RGB8);
        cv::Mat input = rgb->image.rowRange(0, height);
        if (!input.isContinuous())
            input = input.clone();

        const Clock::time_point start = Clock::now();
        cv::Mat depth = model.infer(input, K);
        busy += seconds_between(start, Clock::now());
        ++frames;

        float factor = 1.f;
        if (!model.metric())
        {
            scale = ground.update(depth, K, R, t);
            if (scale <= 0)
            {
                ROS_WARN_THROTTLE(5, "mono_depth: no floor scale yet (%zu floor samples, %d needed)", ground.samples(),
                                  gs.min_samples);
                continue;
            }
            factor = static_cast<float>(scale);
        }
        for (int y = 0; y < height; ++y)
        {
            float *row = depth.ptr<float>(y);
            for (int x = 0; x < width; ++x)
            {
                const float d = row[x] * factor;
                row[x] = (d > 0.f && d <= far) ? d : inf;
            }
        }
        pub_depth.publish(cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::TYPE_32FC1, depth).toImageMsg());
        info_out.header = msg->header;
        pub_info.publish(info_out);

        const Clock::time_point now = Clock::now();
        const double elapsed = seconds_between(last_log, now);
        if (elapsed >= log_period)
        {
            char extra[96] = "";
            if (!model.metric())
                std::snprintf(extra, sizeof(extra), ", floor scale %.3f (%zu samples)", scale, ground.samples());
            ROS_INFO("mono_depth: %s: %.0f ms/frame, %.1f Hz out, %d frames skipped%s", model.model().c_str(),
                     1e3 * busy / frames, frames / elapsed, latest.take_dropped(), extra);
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
                std::fprintf(stderr, "usage: mono_depth_node --check <model.onnx> <cuda|cpu>\n");
                return 2;
            }
            return check(argv[2], argv[3]);
        }
        return run(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "mono_depth: %s\n", e.what());
        if (ros::isInitialized())
            ROS_FATAL("mono_depth: %s", e.what());
        return 1;
    }
}
