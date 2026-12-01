cmake_minimum_required(VERSION 3.0.2)
project(depth_pro2_ros)

set(CMAKE_CXX_STANDARD 17)  # ONNX Runtime 1.22's headers
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(catkin REQUIRED COMPONENTS roscpp sensor_msgs cv_bridge image_transport)
find_package(OpenCV REQUIRED COMPONENTS core)

# ONNX Runtime's C++ library (GPU build): -DONNXRUNTIME_ROOTDIR=<its folder, with include/ and lib/>
# (setup_workspace.py onnxruntime downloads it, build passes it). Linked by full path: the binary finds it by RPATH,
# and ONNX Runtime loads its CUDA provider from the same folder.
set(ONNXRUNTIME_ROOTDIR "" CACHE PATH "ONNX Runtime folder (include/, lib/)")
if(NOT EXISTS "${ONNXRUNTIME_ROOTDIR}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime not found in '${ONNXRUNTIME_ROOTDIR}': pass -DONNXRUNTIME_ROOTDIR=<its folder> "
                      "(./setup_workspace.py --config setup.yaml onnxruntime build)")
endif()
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOTDIR}/lib/libonnxruntime.so")

catkin_package()

include_directories(${catkin_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_ROOTDIR}/include)
add_executable(depth_pro2_node src/depth_pro2_node.cpp)
target_link_libraries(depth_pro2_node ${catkin_LIBRARIES} ${OpenCV_LIBS} ${ONNXRUNTIME_LIB})
