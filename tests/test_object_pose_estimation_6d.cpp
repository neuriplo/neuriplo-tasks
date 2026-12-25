#include "neuriplo/tasks/core/model_info.hpp"
#include "neuriplo/tasks/core/result_types.hpp"
#include "neuriplo/tasks/object_pose_estimation_6d/object_pose_estimation_6d_task.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

using namespace neuriplo_tasks;

namespace {

ModelInfo makeModelInfo() {
    ModelInfo info;
    info.input_shapes = {{1, 3, 640, 640}};
    info.input_formats = {"FORMAT_NCHW"};
    info.input_names = {"images"};
    info.output_names = {"output0"};
    info.input_types = {PixelType::Float32};
    return info;
}

} // namespace

TEST(ObjectPoseEstimation6DTest, ResultDefaults) {
    const ObjectPose6D pose;
    const std::array<float, 9> identity = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    EXPECT_EQ(pose.rotation, identity);
    EXPECT_EQ(pose.translation, (std::array<float, 3>{0.0F, 0.0F, 0.0F}));
    EXPECT_FLOAT_EQ(pose.confidence, 0.0F);
    EXPECT_EQ(pose.track_id, -1);
}

TEST(ObjectPoseEstimation6DTest, TaskTypeAndPendingContract) {
    ObjectPoseEstimation6DTask task(makeModelInfo(), "foundationpose");
    EXPECT_EQ(task.getTaskType(), TaskType::ObjectPoseEstimation6D);
    EXPECT_EQ(task.getRequiredFrames(), 1);

    std::vector<Image> images;
    EXPECT_THROW({ (void)task.preprocess(images); }, std::logic_error);
    EXPECT_THROW({ (void)task.postprocess(Size(640, 480), {}); }, std::logic_error);
}

TEST(ObjectPoseEstimation6DTest, RejectsUnsupportedModelName) {
    EXPECT_THROW({ ObjectPoseEstimation6DTask task(makeModelInfo(), "unknown_pose"); }, std::invalid_argument);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
