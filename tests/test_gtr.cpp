#include "neuriplo/tasks/core/image_matrix.hpp"
#include "neuriplo/tasks/core/model_info.hpp"
#include "neuriplo/tasks/core/segmentation_types.hpp"
#include "neuriplo/tasks/core/task_config.hpp"
#include "neuriplo/tasks/core/task_factory.hpp"
#include "neuriplo/tasks/human_pose_estimation_2d/human_pose_estimation_2d_task.hpp"
#include "neuriplo/tasks/instance_segmentation/instance_segmentation_task.hpp"
#include "neuriplo/tasks/object_detection/object_detection_task.hpp"
#include "vision_test_utils.hpp"

#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <stdexcept>
#include <variant>

using namespace neuriplo_tasks;

namespace {

ModelInfo createTwoInputModelInfo(const std::vector<std::string>& output_names = {"labels", "boxes", "scores"}) {
    ModelInfo info;
    info.input_shapes = {{1, 3, 640, 640}, {1, 2}};
    info.input_formats = {"FORMAT_NCHW", "FORMAT_NCHW"};
    info.input_names = {"images", "orig_target_sizes"};
    info.output_names = output_names;
    info.input_types = {neuriplo_tasks::PixelType::Float32, neuriplo_tasks::PixelType::Int32};
    info.input_datatypes = {"FP32", "INT64"};
    return info;
}

ModelInfo createDepthModelInfo() {
    ModelInfo info;
    info.input_shapes = {{1, 3, 640, 640}};
    info.input_formats = {"FORMAT_NCHW"};
    info.input_names = {"images"};
    info.output_names = {"pred_depth"};
    info.input_types = {neuriplo_tasks::PixelType::Float32};
    return info;
}

std::array<int64_t, 2> decodeInt64Pair(const std::vector<uint8_t>& bytes) {
    std::array<int64_t, 2> values{};
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(int64_t));
    return values;
}

void expectImageNetPreprocess(const std::vector<std::vector<uint8_t>>& outputs, const Image& image) {
    ASSERT_EQ(outputs.size(), 2u);
    ASSERT_EQ(outputs[0].size(), 3u * 640u * 640u * sizeof(float));
    ASSERT_EQ(outputs[1].size(), 2u * sizeof(int64_t));

    float first_pixel = 0.0f;
    std::memcpy(&first_pixel, outputs[0].data(), sizeof(first_pixel));
    constexpr float kExpectedPixel = (127.0f / 255.0f - 0.485f) / 0.229f;
    EXPECT_NEAR(first_pixel, kExpectedPixel, 1e-5f);

    const auto original_size = decodeInt64Pair(outputs[1]);
    EXPECT_EQ(original_size[0], image.width());
    EXPECT_EQ(original_size[1], image.height());
}

} // namespace

// ---------------------------------------------------------------------------
// Factory Routing
// ---------------------------------------------------------------------------

TEST(GtrFactoryRoutingTest, DetectionModels) {
    const auto info = createTwoInputModelInfo();
    const std::vector<std::string> types = {"gtr",          "gtr_s", "gtr_m",   "gtr_l",   "gtr_x",
                                            "gtr_s_obj365", "GTR-S", " GTR M ", "gtr_det", "GTR-S-OBJ365"};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::Detection) << "Wrong task type for: " << type;
    }
}

TEST(GtrFactoryRoutingTest, SegmentationModels) {
    const auto info = createTwoInputModelInfo({"labels", "boxes", "scores", "masks"});
    const std::vector<std::string> types = {"gtrseg",    "gtr_seg",   "gtr_seg_s", "gtr_seg_m",
                                            "gtr_seg_l", "gtr_seg_x", "GTR-SEG-S", "gtrseg_s_coco"};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::InstanceSegmentation) << "Wrong task type for: " << type;
    }
}

TEST(GtrFactoryRoutingTest, PoseModels) {
    const auto info = createTwoInputModelInfo({"scores", "labels", "keypoints"});
    const std::vector<std::string> types = {"gtrpose",    "gtr_pose",   "gtr_pose_s", "gtr_pose_m",
                                            "gtr_pose_l", "gtr_pose_x", "GTR-POSE-S", "gtrpose_s_coco"};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::HumanPoseEstimation2D) << "Wrong task type for: " << type;
    }
}

TEST(GtrFactoryRoutingTest, DepthModels) {
    const auto info = createDepthModelInfo();
    const std::vector<std::string> types = {"gtrdepth",    "gtr_depth",   "gtr_depth_s",
                                            "gtr_depth_m", "GTR-DEPTH-L", "gtrdepth_x"};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::DepthEstimation) << "Wrong task type for: " << type;
    }
}

TEST(GtrFactoryRoutingTest, UnsupportedTasksAreRejected) {
    const auto two_input = createTwoInputModelInfo();
    const auto depth = createDepthModelInfo();
    for (const char* type : {"gtrsemseg", "gtr_semseg_s", "gtr_semantic_seg", "gtrsemseg_s_cityscapes"}) {
        EXPECT_THROW(TaskFactory::createTaskInstance(type, two_input), std::invalid_argument) << type;
    }
    for (const char* type : {"gtrobb", "gtrobb_s", "gtr_obb_s", "gtr_oriented_det"}) {
        EXPECT_THROW(TaskFactory::createTaskInstance(type, depth), std::invalid_argument) << type;
    }
}

// ---------------------------------------------------------------------------
// Task Wiring and Preprocessing
// ---------------------------------------------------------------------------

TEST(GtrTaskTest, DetectionPreprocessUsesImageNetAndOriginalSize) {
    const auto info = createTwoInputModelInfo();
    auto task = TaskFactory::createTaskInstance("gtr_s", info);
    ASSERT_NE(task, nullptr);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    expectImageNetPreprocess(task->preprocess({img}), img);
}

TEST(GtrTaskTest, SegmentationPreprocessUsesImageNetAndOriginalSize) {
    const auto info = createTwoInputModelInfo({"labels", "boxes", "scores", "masks"});
    auto task = TaskFactory::createTaskInstance("gtr_seg_s", info);
    ASSERT_NE(task, nullptr);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    expectImageNetPreprocess(task->preprocess({img}), img);
}

TEST(GtrTaskTest, PosePreprocessUsesImageNetAndOriginalSize) {
    const auto info = createTwoInputModelInfo({"scores", "labels", "keypoints"});
    auto task = TaskFactory::createTaskInstance("gtr_pose_s", info);
    ASSERT_NE(task, nullptr);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    expectImageNetPreprocess(task->preprocess({img}), img);
}

TEST(GtrTaskTest, DepthPreprocessUsesImageNetNormalization) {
    const auto info = createDepthModelInfo();
    auto task = TaskFactory::createTaskInstance("gtr_depth_s", info);
    ASSERT_NE(task, nullptr);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    const auto outputs = task->preprocess({img});
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_EQ(outputs[0].size(), 3u * 640u * 640u * sizeof(float));

    float first_pixel = 0.0f;
    std::memcpy(&first_pixel, outputs[0].data(), sizeof(first_pixel));
    constexpr float kExpectedPixel = (127.0f / 255.0f - 0.485f) / 0.229f;
    EXPECT_NEAR(first_pixel, kExpectedPixel, 1e-5f);
}

// ---------------------------------------------------------------------------
// Postprocessing
// ---------------------------------------------------------------------------

TEST(GtrDetectionTest, ResolvesOutputNamesAndBuildsDetection) {
    auto info = createTwoInputModelInfo({"scores", "labels", "boxes"});
    auto task = TaskFactory::createTaskInstance("gtr_m", info);
    ASSERT_NE(task, nullptr);

    const int num_dets = 2;
    std::vector<TensorElement> scores = {0.9f, 0.1f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(5), static_cast<int64_t>(1)};
    std::vector<TensorElement> boxes = {100.0f, 100.0f, 300.0f, 300.0f, 0.0f, 0.0f, 10.0f, 10.0f};

    const auto results =
        task->postprocess(Size(640, 480), {Tensor(scores, {1, num_dets}), Tensor(labels, {1, num_dets}),
                                           Tensor(boxes, {1, num_dets, 4})});
    ASSERT_EQ(results.size(), 1u);
    const auto& det = std::get<Detection>(results[0]);
    EXPECT_FLOAT_EQ(det.class_confidence, 0.9f);
    EXPECT_EQ(det.class_id, 5);
    EXPECT_EQ(det.bbox, BoundingBox(100, 100, 200, 200));
}

TEST(GtrSegmentationTest, BuildsMaskFromLogits) {
    TaskConfig config;
    config.mask_threshold = 0.0f;
    auto task = TaskFactory::createTaskInstance(
        "gtr_seg_s", createTwoInputModelInfo({"labels", "boxes", "scores", "masks"}), config);
    ASSERT_NE(task, nullptr);

    const int num_dets = 1;
    const int mask_h = 4;
    const int mask_w = 4;
    std::vector<TensorElement> masks(static_cast<size_t>(mask_h * mask_w), 1.0f);
    std::vector<TensorElement> scores = {0.9f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(5)};
    std::vector<TensorElement> boxes = {100.0f, 100.0f, 300.0f, 300.0f};

    const auto results = task->postprocess(
        Size(640, 480), {Tensor(labels, {1, num_dets}), Tensor(boxes, {1, num_dets, 4}), Tensor(scores, {1, num_dets}),
                         Tensor(masks, {1, num_dets, mask_h, mask_w})});
    ASSERT_EQ(results.size(), 1u);
    const auto& seg = std::get<InstanceSegmentation>(results[0]);
    EXPECT_EQ(seg.bbox, BoundingBox(100, 100, 200, 200));
    EXPECT_EQ(seg.mask_height, 480);
    EXPECT_EQ(seg.mask_width, 640);
    ASSERT_FALSE(seg.mask.empty());
    const Image& mask = toImage(seg.mask);
    EXPECT_GT(mask.ptr<uint8_t>(150)[150], 0);
    EXPECT_EQ(mask.ptr<uint8_t>(50)[50], 0);
}

TEST(GtrPoseTest, DecodesKeypointsInGtrOutputOrder) {
    auto info = createTwoInputModelInfo({"scores", "labels", "keypoints"});
    auto task = TaskFactory::createTaskInstance("gtr_pose_s", info);
    ASSERT_NE(task, nullptr);

    const int num_dets = 2;
    const int num_kpts = 2;
    std::vector<TensorElement> scores = {0.9f, 0.1f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(1), static_cast<int64_t>(1)};
    std::vector<TensorElement> keypoints = {10.0f, 20.0f, 30.0f, 40.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const auto results =
        task->postprocess(Size(640, 480), {Tensor(scores, {1, num_dets}), Tensor(labels, {1, num_dets}),
                                           Tensor(keypoints, {1, num_dets, num_kpts, 2})});
    ASSERT_EQ(results.size(), 1u);
    const auto& pose = std::get<HumanPose2D>(results[0]);
    EXPECT_NEAR(pose.score, 0.9f, 0.01f);
    ASSERT_EQ(pose.keypoints.size(), 2u);
    EXPECT_NEAR(pose.keypoints[0].x, 10.0f, 0.1f);
    EXPECT_NEAR(pose.keypoints[0].y, 20.0f, 0.1f);
    EXPECT_NEAR(pose.keypoints[0].confidence, 1.0f, 0.01f);
    EXPECT_EQ(pose.bbox, BoundingBox(10, 20, 20, 20));
}

TEST(GtrPoseTest, DefaultOutputOrderUsesScoresLabelsKeypoints) {
    auto info = createTwoInputModelInfo({});
    HumanPoseEstimation2DTask task(info, "gtr_pose_s");

    std::vector<TensorElement> scores = {0.9f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(1)};
    std::vector<TensorElement> keypoints = {10.0f, 20.0f, 30.0f, 40.0f};

    const auto results = task.postprocess(
        Size(640, 480), {Tensor(scores, {1, 1}), Tensor(labels, {1, 1}), Tensor(keypoints, {1, 1, 2, 2})});
    ASSERT_EQ(results.size(), 1u);
    const auto& pose = std::get<HumanPose2D>(results[0]);
    EXPECT_NEAR(pose.keypoints[0].x, 10.0f, 0.1f);
    EXPECT_EQ(pose.bbox, BoundingBox(10, 20, 20, 20));
}

TEST(GtrDepthTest, DecodesMetricDepthMap) {
    auto task = TaskFactory::createTaskInstance("gtr_depth_s", createDepthModelInfo());
    ASSERT_NE(task, nullptr);

    std::vector<TensorElement> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const auto results = task->postprocess(Size(3, 2), {Tensor(data, {1, 2, 3})});
    ASSERT_EQ(results.size(), 1u);
    const auto& depth = std::get<DepthEstimation>(results[0]);
    EXPECT_EQ(depth.depth.rows(), 2);
    EXPECT_EQ(depth.depth.cols(), 3);
    EXPECT_FLOAT_EQ(depth.min_depth, 1.0f);
    EXPECT_FLOAT_EQ(depth.max_depth, 6.0f);
    const Image& raw = toImage(depth.depth);
    EXPECT_FLOAT_EQ(raw.ptr<float>(0)[0], 1.0f);
    EXPECT_FLOAT_EQ(raw.ptr<float>(1)[2], 6.0f);
}
