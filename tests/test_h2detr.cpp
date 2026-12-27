#include "neuriplo/tasks/core/image_matrix.hpp"
#include "neuriplo/tasks/core/model_info.hpp"
#include "neuriplo/tasks/core/segmentation_types.hpp"
#include "neuriplo/tasks/core/task_config.hpp"
#include "neuriplo/tasks/core/task_factory.hpp"
#include "neuriplo/tasks/instance_segmentation/instance_segmentation_task.hpp"
#include "neuriplo/tasks/object_detection/object_detection_task.hpp"
#include "vision_test_utils.hpp"

#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include <variant>

using namespace neuriplo_tasks;

namespace {

ModelInfo createDetectionModelInfo() {
    ModelInfo info;
    info.input_shapes = {{1, 3, 640, 640}, {1, 2}};
    info.input_formats = {"FORMAT_NCHW", "FORMAT_NCHW"};
    info.input_names = {"images", "orig_target_sizes"};
    info.output_names = {"labels", "boxes", "scores"};
    info.input_types = {neuriplo_tasks::PixelType::Float32, neuriplo_tasks::PixelType::Int32};
    info.input_datatypes = {"FP32", "INT64"};
    return info;
}

ModelInfo createSegmentationModelInfo() {
    ModelInfo info = createDetectionModelInfo();
    info.output_names = {"labels", "boxes", "scores", "masks"};
    return info;
}

std::array<int64_t, 2> decodeInt64Pair(const std::vector<uint8_t>& bytes) {
    std::array<int64_t, 2> values{};
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(int64_t));
    return values;
}

const Detection& asDetection(const Result& result) { return std::get<Detection>(result); }

} // namespace

// ---------------------------------------------------------------------------
// Factory Routing
// ---------------------------------------------------------------------------

TEST(H2DetrFactoryRoutingTest, DetectionModels) {
    const auto info = createDetectionModelInfo();
    const std::vector<std::string> types = {"h2detr",   "h2detr_n",          "h2detr_s", "h2detr_m",  "h2detr_l",
                                            "h2detr_x", "h2detr_visdrone_s", "H2-DETR",  "H2_DETR_S", " h2 detr m "};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::Detection) << "Wrong task type for: " << type;
    }
}

TEST(H2DetrFactoryRoutingTest, SegmentationModels) {
    const auto info = createSegmentationModelInfo();
    const std::vector<std::string> types = {"h2detrseg",    "h2detr_seg",   "h2detr_seg_s", "h2detr_seg_m",
                                            "h2detr_seg_l", "h2detr_seg_x", "H2-DETR-SEG",  "h2_detr_seg_s"};

    for (const auto& type : types) {
        auto task = TaskFactory::createTaskInstance(type, info);
        ASSERT_NE(task, nullptr) << "Failed to create task for type: " << type;
        EXPECT_EQ(task->getTaskType(), TaskType::InstanceSegmentation) << "Wrong task type for: " << type;
    }
}

TEST(H2DetrFactoryRoutingTest, SegmentationMatcherPrecedesDetection) {
    auto task = TaskFactory::createTaskInstance("h2detr_seg_l", createSegmentationModelInfo());
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->getTaskType(), TaskType::InstanceSegmentation);
}

// ---------------------------------------------------------------------------
// Task Wiring and Preprocessing
// ---------------------------------------------------------------------------

TEST(H2DetrDetectionTaskTest, DirectTaskUsesEdgeCrafterContract) {
    const auto info = createDetectionModelInfo();
    ObjectDetectionTask task(info, "H2-DETR-S");
    EXPECT_EQ(task.getTaskType(), TaskType::Detection);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    const auto outputs = task.preprocess({img});
    ASSERT_EQ(outputs.size(), 2u);
    ASSERT_EQ(outputs[0].size(), 3u * 640u * 640u * sizeof(float));
    ASSERT_EQ(outputs[1].size(), 2u * sizeof(int64_t));

    float first_pixel = 0.0f;
    std::memcpy(&first_pixel, outputs[0].data(), sizeof(first_pixel));
    constexpr float kExpectedPixel = (127.0f / 255.0f - 0.485f) / 0.229f;
    EXPECT_NEAR(first_pixel, kExpectedPixel, 1e-5f);

    const auto original_size = decodeInt64Pair(outputs[1]);
    EXPECT_EQ(original_size[0], img.width());
    EXPECT_EQ(original_size[1], img.height());
}

TEST(H2DetrInstanceSegmentationTaskTest, DirectTaskUsesEdgeCrafterContract) {
    const auto info = createSegmentationModelInfo();
    InstanceSegmentationTask task(info, "H2-DETR-SEG-S");
    EXPECT_EQ(task.getTaskType(), TaskType::InstanceSegmentation);

    const auto img = neuriplo_tasks::vision_test::makeImage(456, 123, 3, 127);
    const auto outputs = task.preprocess({img});
    ASSERT_EQ(outputs.size(), 2u);
    ASSERT_EQ(outputs[0].size(), 3u * 640u * 640u * sizeof(float));
    ASSERT_EQ(outputs[1].size(), 2u * sizeof(int64_t));

    float first_pixel = 0.0f;
    std::memcpy(&first_pixel, outputs[0].data(), sizeof(first_pixel));
    constexpr float kExpectedPixel = (127.0f / 255.0f - 0.485f) / 0.229f;
    EXPECT_NEAR(first_pixel, kExpectedPixel, 1e-5f);

    const auto original_size = decodeInt64Pair(outputs[1]);
    EXPECT_EQ(original_size[0], img.width());
    EXPECT_EQ(original_size[1], img.height());
}

// ---------------------------------------------------------------------------
// Detection Postprocessing
// ---------------------------------------------------------------------------

TEST(H2DetrDetectionTest, ResolvesOutputNamesAndBuildsDetection) {
    auto info = createDetectionModelInfo();
    info.output_names = {"scores", "labels", "boxes"};
    auto task = TaskFactory::createTaskInstance("h2detr_m", info);
    ASSERT_NE(task, nullptr);

    const int num_dets = 2;
    std::vector<TensorElement> scores = {0.9f, 0.1f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(5), static_cast<int64_t>(1)};
    std::vector<TensorElement> boxes = {100.0f, 100.0f, 300.0f, 300.0f, 0.0f, 0.0f, 10.0f, 10.0f};

    std::vector<Tensor> tensors = {
        Tensor(scores, {1, num_dets}),
        Tensor(labels, {1, num_dets}),
        Tensor(boxes, {1, num_dets, 4}),
    };

    const auto results = task->postprocess(Size(640, 480), tensors);
    ASSERT_EQ(results.size(), 1u);
    const auto& det = asDetection(results[0]);
    EXPECT_FLOAT_EQ(det.class_confidence, 0.9f);
    EXPECT_EQ(det.class_id, 5);
    EXPECT_EQ(det.bbox, BoundingBox(100, 100, 200, 200));
}

TEST(H2DetrDetectionTest, SplitsBatchedOutputs) {
    auto info = createDetectionModelInfo();
    auto task = TaskFactory::createTaskInstance("h2detr", info);
    ASSERT_NE(task, nullptr);

    const int batch = 2;
    const int num_dets = 2;
    std::vector<TensorElement> labels(static_cast<size_t>(batch * num_dets), static_cast<int64_t>(0));
    std::vector<TensorElement> scores(static_cast<size_t>(batch * num_dets), 0.0f);
    std::vector<TensorElement> boxes(static_cast<size_t>(batch * num_dets * 4), 0.0f);

    scores[0] = 0.9f;
    labels[0] = static_cast<int64_t>(3);
    boxes[0] = 10.0f;
    boxes[1] = 20.0f;
    boxes[2] = 30.0f;
    boxes[3] = 40.0f;

    scores[3] = 0.8f;
    labels[3] = static_cast<int64_t>(7);
    boxes[12] = 50.0f;
    boxes[13] = 60.0f;
    boxes[14] = 70.0f;
    boxes[15] = 80.0f;

    std::vector<Tensor> tensors = {
        Tensor(labels, {batch, num_dets}),
        Tensor(boxes, {batch, num_dets, 4}),
        Tensor(scores, {batch, num_dets}),
    };

    const auto results = task->postprocess(Size(640, 480), tensors);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(asDetection(results[0]).class_id, 3);
    EXPECT_EQ(asDetection(results[0]).bbox, BoundingBox(10, 20, 20, 20));
    EXPECT_EQ(asDetection(results[1]).class_id, 7);
    EXPECT_EQ(asDetection(results[1]).bbox, BoundingBox(50, 60, 20, 20));
}

// ---------------------------------------------------------------------------
// Instance Segmentation Postprocessing
// ---------------------------------------------------------------------------

TEST(H2DetrSegmentationTest, ResolvesOutputNamesAndBuildsMask) {
    auto info = createSegmentationModelInfo();
    info.output_names = {"masks", "scores", "labels", "boxes"};
    auto task = TaskFactory::createTaskInstance("h2detr_seg_s", info);
    ASSERT_NE(task, nullptr);

    const int num_dets = 1;
    const int mask_h = 4;
    const int mask_w = 4;
    std::vector<TensorElement> masks(static_cast<size_t>(mask_h * mask_w), 1.0f);
    std::vector<TensorElement> scores = {0.9f};
    std::vector<TensorElement> labels = {static_cast<int64_t>(5)};
    std::vector<TensorElement> boxes = {100.0f, 100.0f, 300.0f, 300.0f};

    std::vector<Tensor> tensors = {
        Tensor(masks, {1, num_dets, mask_h, mask_w}),
        Tensor(scores, {1, num_dets}),
        Tensor(labels, {1, num_dets}),
        Tensor(boxes, {1, num_dets, 4}),
    };

    const auto results = task->postprocess(Size(640, 480), tensors);
    ASSERT_EQ(results.size(), 1u);
    const auto& seg = std::get<InstanceSegmentation>(results[0]);
    EXPECT_FLOAT_EQ(seg.class_confidence, 0.9f);
    EXPECT_EQ(seg.class_id, 5);
    EXPECT_EQ(seg.bbox, BoundingBox(100, 100, 200, 200));
    EXPECT_EQ(seg.mask_height, 480);
    EXPECT_EQ(seg.mask_width, 640);
    ASSERT_FALSE(seg.mask.empty());
    EXPECT_EQ(seg.mask.rows(), 480);
    EXPECT_EQ(seg.mask.cols(), 640);

    const Image& mask = toImage(seg.mask);
    EXPECT_GT(mask.ptr<uint8_t>(150)[150], 0);
    EXPECT_EQ(mask.ptr<uint8_t>(50)[50], 0);
}

TEST(H2DetrSegmentationTest, SplitsBatchedOutputs) {
    auto info = createSegmentationModelInfo();
    auto task = TaskFactory::createTaskInstance("h2detr_seg", info);
    ASSERT_NE(task, nullptr);

    const int batch = 2;
    const int num_dets = 1;
    const int mask_h = 2;
    const int mask_w = 2;
    std::vector<TensorElement> labels = {static_cast<int64_t>(1), static_cast<int64_t>(2)};
    std::vector<TensorElement> scores = {0.9f, 0.8f};
    std::vector<TensorElement> boxes = {10.0f, 10.0f, 50.0f, 50.0f, 60.0f, 60.0f, 100.0f, 100.0f};
    std::vector<TensorElement> masks(static_cast<size_t>(batch * num_dets * mask_h * mask_w), 1.0f);

    std::vector<Tensor> tensors = {
        Tensor(labels, {batch, num_dets}),
        Tensor(boxes, {batch, num_dets, 4}),
        Tensor(scores, {batch, num_dets}),
        Tensor(masks, {batch, num_dets, mask_h, mask_w}),
    };

    const auto results = task->postprocess(Size(640, 480), tensors);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(std::get<InstanceSegmentation>(results[0]).class_id, 1);
    EXPECT_EQ(std::get<InstanceSegmentation>(results[1]).class_id, 2);
}

TEST(H2DetrSegmentationTest, PolygonOutputAvailableThroughTaskConfig) {
    TaskConfig config;
    config.segmentation_output = SegmentationOutput::Polygon;
    auto task = TaskFactory::createTaskInstance("h2detr_seg_s", createSegmentationModelInfo(), config);
    ASSERT_NE(task, nullptr);

    const int num_dets = 1;
    const int mask_h = 4;
    const int mask_w = 4;
    std::vector<TensorElement> labels = {static_cast<int64_t>(0)};
    std::vector<TensorElement> scores = {0.9f};
    std::vector<TensorElement> boxes = {10.0f, 10.0f, 50.0f, 50.0f};
    std::vector<TensorElement> masks(static_cast<size_t>(mask_h * mask_w), 1.0f);

    std::vector<Tensor> tensors = {
        Tensor(labels, {1, num_dets}),
        Tensor(boxes, {1, num_dets, 4}),
        Tensor(scores, {1, num_dets}),
        Tensor(masks, {1, num_dets, mask_h, mask_w}),
    };

    const auto results = task->postprocess(Size(640, 480), tensors);
    ASSERT_EQ(results.size(), 1u);
    const auto& seg = std::get<InstanceSegmentation>(results[0]);
    EXPECT_FALSE(seg.polygons.empty());
    EXPECT_TRUE(seg.mask.empty());
    EXPECT_EQ(seg.mask_height, 0);
    EXPECT_EQ(seg.mask_width, 0);
}
