#include "voxel_map.h"

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <csignal>
#include <sys/resource.h>

namespace
{
std::unique_ptr<VoxelOctoTree> makeTree(int layer = 0)
{
  auto tree = std::make_unique<VoxelOctoTree>(2, layer, 5, 50, 0.0025f);
  tree->layer_init_num_ = {5, 6, 7};
  tree->voxel_center_[0] = 1.25 + layer;
  tree->voxel_center_[1] = -3.5;
  tree->voxel_center_[2] = 7.75;
  tree->quater_length_ = 0.25f / (1 << layer);
  tree->octo_state_ = layer == 2 ? 0 : 1;
  tree->new_points_ = 2;
  tree->init_octo_ = layer != 2;
  tree->update_enable_ = layer != 1;
  auto &p = *tree->plane_ptr_;
  p.center_ << 1.2, 3.4, 5.6;
  p.normal_ << 0, 0, 1;
  p.x_normal_ << 1, 0, 0;
  p.y_normal_ << 0, 1, 0;
  p.covariance_ = M3D::Identity() * 0.125;
  p.plane_var_.setIdentity(); p.plane_var_ *= 0.004;
  p.radius_ = 2.5f;
  p.min_eigen_value_ = 0.001f;
  p.mid_eigen_value_ = 0.1f;
  p.max_eigen_value_ = 0.25f;
  p.d_ = -5.6f;
  p.points_size_ = 42;
  p.is_plane_ = layer == 1;
  p.is_init_ = true;
  p.id_ = 1234 + layer;
  p.is_update_ = true;
  pointWithVar point;
  point.point_b << 1, 2, 3;
  point.point_i << 4, 5, 6;
  point.point_w << -7, 8, 9;
  point.normal << -1, 0, 0;
  point.var_nostate.setConstant(0.12);
  point.body_var.setConstant(0.23);
  point.var.setConstant(0.34);
  point.point_crossmat.setConstant(0.45);
  tree->temp_points_.assign(2, point);
  if (layer < 2) tree->leaves_[3 + layer] = makeTree(layer + 1).release();
  return tree;
}

void expectTree(const VoxelOctoTree &a, const VoxelOctoTree &b)
{
  EXPECT_EQ(a.layer_, b.layer_); EXPECT_EQ(a.octo_state_, b.octo_state_);
  EXPECT_EQ(a.layer_init_num_, b.layer_init_num_);
  for (int i = 0; i < 3; ++i) EXPECT_EQ(a.voxel_center_[i], b.voxel_center_[i]);
  EXPECT_EQ(a.quater_length_, b.quater_length_); EXPECT_EQ(a.planer_threshold_, b.planer_threshold_);
  EXPECT_EQ(a.points_size_threshold_, b.points_size_threshold_); EXPECT_EQ(a.update_size_threshold_, b.update_size_threshold_);
  EXPECT_EQ(a.max_points_num_, b.max_points_num_); EXPECT_EQ(a.max_layer_, b.max_layer_);
  EXPECT_EQ(a.new_points_, b.new_points_); EXPECT_EQ(a.init_octo_, b.init_octo_); EXPECT_EQ(a.update_enable_, b.update_enable_);
  const auto &p = *a.plane_ptr_, &q = *b.plane_ptr_;
  EXPECT_EQ(p.center_, q.center_); EXPECT_EQ(p.normal_, q.normal_);
  EXPECT_EQ(p.x_normal_, q.x_normal_); EXPECT_EQ(p.y_normal_, q.y_normal_);
  EXPECT_EQ(p.covariance_, q.covariance_); EXPECT_EQ(p.plane_var_, q.plane_var_);
  EXPECT_EQ(p.radius_, q.radius_); EXPECT_EQ(p.d_, q.d_); EXPECT_EQ(p.points_size_, q.points_size_);
  EXPECT_EQ(p.min_eigen_value_, q.min_eigen_value_); EXPECT_EQ(p.mid_eigen_value_, q.mid_eigen_value_);
  EXPECT_EQ(p.max_eigen_value_, q.max_eigen_value_); EXPECT_EQ(p.id_, q.id_);
  EXPECT_EQ(p.is_plane_, q.is_plane_); EXPECT_EQ(p.is_init_, q.is_init_); EXPECT_EQ(p.is_update_, q.is_update_);
  ASSERT_EQ(a.temp_points_.size(), b.temp_points_.size());
  for (size_t i = 0; i < a.temp_points_.size(); ++i)
  {
    const auto &u = a.temp_points_[i], &v = b.temp_points_[i];
    EXPECT_EQ(u.point_b, v.point_b); EXPECT_EQ(u.point_i, v.point_i); EXPECT_EQ(u.point_w, v.point_w);
    EXPECT_EQ(u.normal, v.normal); EXPECT_EQ(u.var_nostate, v.var_nostate);
    EXPECT_EQ(u.body_var, v.body_var); EXPECT_EQ(u.var, v.var); EXPECT_EQ(u.point_crossmat, v.point_crossmat);
  }
  for (int i = 0; i < 8; ++i)
  {
    ASSERT_EQ(a.leaves_[i] != nullptr, b.leaves_[i] != nullptr);
    if (a.leaves_[i]) expectTree(*a.leaves_[i], *b.leaves_[i]);
  }
}

VoxelMapConfig config(bool cache = true)
{
  VoxelMapConfig c{};
  c.max_voxel_size_ = 1;
  c.max_layer_ = 2;
  c.max_iterations_ = 5;
  c.layer_init_num_ = {5, 5, 5};
  c.max_points_num_ = 50;
  c.planner_threshold_ = 0.0025;
  c.beam_err_ = 0.05;
  c.dept_err_ = 0.02;
  c.sigma_num_ = 3;
  c.half_map_size = 2;
  c.sliding_thresh = 8;
  c.map_sliding_en = true;
  c.disk_cache_en = cache;
  return c;
}

class VoxelCacheTest : public ::testing::Test
{
protected:
  std::filesystem::path base, directory;
  void SetUp() override
  {
    ros::Time::init();
    char name[] = "/tmp/fast-livo-voxel-test-XXXXXX";
    const char *path = ::mkdtemp(name);
    ASSERT_NE(nullptr, path);
    base = path;
    directory = base / "cache";
  }
  void TearDown() override { if (!base.empty()) std::filesystem::remove_all(base); }
};

TEST_F(VoxelCacheTest, DeepRoundTripAndReuseOfStorage)
{
  VoxelDiskCache cache(directory.string());
  const VOXEL_LOCATION key(-17, 2, -3);
  auto source = makeTree();
  uint64_t allocated = 0;
  for (int i = 0; i < 10; ++i)
  {
    cache.store(key, *source);
    EXPECT_EQ(1u, cache.size());
    if (!i) allocated = cache.fileBytes();
    EXPECT_EQ(allocated, cache.fileBytes());
    auto recovered = cache.take(key);
    ASSERT_NE(nullptr, recovered);
    expectTree(*source, *recovered);
    EXPECT_EQ(0u, cache.size());
    EXPECT_EQ(nullptr, cache.take(key));
    EXPECT_THROW(cache.store(key, *source); cache.store(key, *source), VoxelCacheError);
    recovered = cache.take(key);
  }
}

TEST_F(VoxelCacheTest, LockPrecedesCleanupAndRestartClearsOnlyCache)
{
  std::filesystem::create_directories(directory / "old/nested");
  std::ofstream(directory / "old/nested/stale") << "old data";
  std::ofstream(base / "keep") << "unrelated";
  {
    VoxelDiskCache cache(directory.string());
    EXPECT_FALSE(std::filesystem::exists(directory / "old"));
    cache.store(VOXEL_LOCATION(1, 2, 3), *makeTree());
    const auto bytes = std::filesystem::file_size(directory / "voxels.bin");
    EXPECT_THROW(VoxelDiskCache second(directory.string()), VoxelCacheError);
    EXPECT_EQ(bytes, std::filesystem::file_size(directory / "voxels.bin"));
    EXPECT_NE(nullptr, cache.take(VOXEL_LOCATION(1, 2, 3)));
  }
  VoxelDiskCache next_session(directory.string());
  EXPECT_EQ(0u, std::filesystem::file_size(directory / "voxels.bin"));
  EXPECT_EQ(0u, next_session.size());
  EXPECT_TRUE(std::filesystem::exists(base / "keep"));
}

TEST_F(VoxelCacheTest, RejectsSymlinkDirectoryWithoutDeletingTarget)
{
  std::filesystem::create_directories(base / "target");
  std::ofstream(base / "target/keep") << "unrelated";
  std::filesystem::create_directory_symlink(base / "target", directory);
  EXPECT_THROW(VoxelDiskCache cache(directory.string()), VoxelCacheError);
  EXPECT_TRUE(std::filesystem::exists(base / "target/keep"));
}

TEST_F(VoxelCacheTest, DetectsCorruptionWithoutRemovingIndex)
{
  VoxelDiskCache cache(directory.string());
  const VOXEL_LOCATION key(1, 2, 3);
  cache.store(key, *makeTree());
  std::fstream file(directory / "voxels.bin", std::ios::in | std::ios::out | std::ios::binary);
  file.seekp(-1, std::ios::end); file.put('\x7f'); file.flush();
  EXPECT_THROW(cache.take(key), VoxelCacheError);
  EXPECT_EQ(1u, cache.size());
}

TEST_F(VoxelCacheTest, DetectsTruncatedAndWrongVersionRecords)
{
  const VOXEL_LOCATION key(0, 0, 0);
  {
    VoxelDiskCache cache(directory.string());
    cache.store(key, *makeTree());
    std::filesystem::resize_file(directory / "voxels.bin", cache.fileBytes() - 1);
    EXPECT_THROW(cache.take(key), VoxelCacheError);
  }
  VoxelDiskCache cache(directory.string());
  cache.store(key, *makeTree());
  std::fstream file(directory / "voxels.bin", std::ios::in | std::ios::out | std::ios::binary);
  file.seekp(8); file.put('\xff'); file.flush();
  EXPECT_THROW(cache.take(key), VoxelCacheError);
}

TEST_F(VoxelCacheTest, RestoresWholeTreeOnReturnAndPartialBoundaryIntersection)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  auto original = makeTree();
  const VOXEL_LOCATION key(2, 0, 0);
  cache->store(key, *original);
  VoxelMapManager map(c, empty, std::move(cache));
  map.prepareLocalMap(V3D::Zero()); // window [-2,2), root [2,3) outside
  EXPECT_EQ(0u, map.voxel_map_.count(key));
  map.prepareLocalMap(V3D(0.1, 0, 0)); // overlaps, even below sliding_thresh
  ASSERT_EQ(1u, map.voxel_map_.count(key));
  expectTree(*original, *map.voxel_map_.at(key));
  map.voxel_map_.at(key)->plane_ptr_->d_ = -12.5f;
  map.prepareLocalMap(V3D(10, 0, 0));
  EXPECT_EQ(0u, map.voxel_map_.count(key));
  map.prepareLocalMap(V3D(0.1, 0, 0));
  ASSERT_EQ(1u, map.voxel_map_.count(key));
  EXPECT_FLOAT_EQ(-12.5f, map.voxel_map_.at(key)->plane_ptr_->d_);
}

TEST_F(VoxelCacheTest, RestoredPlaneContributesToMatching)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  auto tree = makeTree();
  auto &plane = *tree->plane_ptr_;
  plane.is_plane_ = true; plane.center_ << 0.5, 0.5, 0.5;
  plane.normal_ << 0, 0, 1; plane.d_ = -0.5;
  cache->store(VOXEL_LOCATION(0, 0, 0), *tree);
  VoxelMapManager map(c, empty, std::move(cache));
  map.prepareLocalMap(V3D::Zero());
  std::vector<pointWithVar> points(1);
  points[0].point_w << 0.5, 0.5, 0.51;
  points[0].var = M3D::Identity() * 0.01;
  std::vector<PointToPlane> matches;
  map.BuildResidualListOMP(points, matches);
  ASSERT_EQ(1u, matches.size());
  EXPECT_NEAR(0.01, matches[0].dis_to_plane_, 1e-6);
}

TEST_F(VoxelCacheTest, WindowRestoresNeighborsAlongAllThreeAxes)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  const std::vector<VOXEL_LOCATION> keys = {{-2, -2, -2}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {-3, 0, 0}, {0, -3, 0}, {0, 0, -3}};
  for (const auto &key : keys) cache->store(key, *makeTree());
  VoxelMapManager map(c, empty, std::move(cache));
  map.prepareLocalMap(V3D::Zero());
  ASSERT_EQ(1u, map.voxel_map_.size());
  EXPECT_EQ(1u, map.voxel_map_.count(keys[0]));
  map.prepareLocalMap(V3D(0.1, 0.1, 0.1));
  ASSERT_EQ(4u, map.voxel_map_.size());
  for (int i = 0; i < 4; ++i) EXPECT_EQ(1u, map.voxel_map_.count(keys[i]));
  map.prepareLocalMap(V3D(-0.1, -0.1, -0.1));
  ASSERT_EQ(4u, map.voxel_map_.size());
  for (int i : {0, 4, 5, 6}) EXPECT_EQ(1u, map.voxel_map_.count(keys[i]));
}

TEST_F(VoxelCacheTest, PendingVoxelContinuesPlaneEstimationAfterRestore)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  VoxelMapManager map(c, empty, std::make_unique<VoxelDiskCache>(directory.string()));
  auto reference_config = config(false);
  VoxelMapManager reference(reference_config, empty);
  std::vector<pointWithVar> points(6);
  const double xy[6][2] = {{0.1, 0.1}, {0.8, 0.1}, {0.2, 0.7}, {0.7, 0.8}, {0.3, 0.4}, {0.6, 0.3}};
  for (int i = 0; i < 6; ++i)
  {
    points[i].point_w << xy[i][0], xy[i][1], 0.5;
    points[i].var = M3D::Identity() * 0.001;
  }
  reference.UpdateVoxelMap(points);
  map.UpdateVoxelMap(std::vector<pointWithVar>(points.begin(), points.begin() + 3));
  const VOXEL_LOCATION key(0, 0, 0);
  ASSERT_FALSE(map.voxel_map_.at(key)->init_octo_);
  map.prepareLocalMap(V3D(10, 0, 0));
  ASSERT_TRUE(map.voxel_map_.empty());
  map.prepareLocalMap(V3D::Zero());
  ASSERT_EQ(3u, map.voxel_map_.at(key)->temp_points_.size());
  map.UpdateVoxelMap(std::vector<pointWithVar>(points.begin() + 3, points.end()));
  const auto &expected = *reference.voxel_map_.at(key)->plane_ptr_;
  const auto &actual = *map.voxel_map_.at(key)->plane_ptr_;
  EXPECT_TRUE(actual.is_plane_);
  EXPECT_EQ(expected.center_, actual.center_);
  EXPECT_EQ(expected.normal_, actual.normal_);
  EXPECT_EQ(expected.plane_var_, actual.plane_var_);
  EXPECT_EQ(expected.points_size_, actual.points_size_);
}

TEST_F(VoxelCacheTest, UpdateRestoresOldVoxelInsteadOfCreatingDuplicate)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  auto tree = makeTree();
  tree->plane_ptr_->is_plane_ = true;
  tree->update_enable_ = false;
  const VOXEL_LOCATION key(-2, 0, 0);
  cache->store(key, *tree);
  VoxelMapManager map(c, empty, std::move(cache));
  pointWithVar point; point.point_w << -2.0, 0.5, 0.5;
  map.UpdateVoxelMap({point});
  ASSERT_EQ(1u, map.voxel_map_.size());
  ASSERT_EQ(1u, map.voxel_map_.count(key)); // exact negative integer must not map to -3
  EXPECT_EQ(tree->plane_ptr_->id_, map.voxel_map_.at(key)->plane_ptr_->id_);
  EXPECT_FALSE(map.voxel_map_.at(key)->update_enable_);
}

TEST_F(VoxelCacheTest, DisabledCacheKeepsLegacySlidingAndInvalidCombinationFails)
{
  auto c = config(false);
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  VoxelMapManager map(c, empty);
  map.voxel_map_.emplace(VOXEL_LOCATION(20, 0, 0), makeTree().release());
  map.prepareLocalMap(V3D::Zero());
  EXPECT_EQ(1u, map.voxel_map_.size());
  EXPECT_FALSE(std::filesystem::exists(directory));
  map.clearMemOutOfMap(2, -2, 2, -2, 2, -2);
  EXPECT_TRUE(map.voxel_map_.empty());
  pointWithVar point; point.point_w << -2.0, 0.5, 0.5;
  map.UpdateVoxelMap({point});
  EXPECT_EQ(1u, map.voxel_map_.count(VOXEL_LOCATION(-3, 0, 0))); // unchanged legacy boundary handling
  c.disk_cache_en = true; c.map_sliding_en = false;
  EXPECT_THROW(VoxelMapManager invalid(c, empty), VoxelCacheError);
}

TEST_F(VoxelCacheTest, VisualizationUsesIndexWithoutLoadingAndDeletesOldRedMarker)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  auto *storage = cache.get();
  cache->store(VOXEL_LOCATION(2, 0, 0), *makeTree());
  VoxelMapManager map(c, empty, std::move(cache));
  map.voxel_map_.emplace(VOXEL_LOCATION(0, 0, 0), makeTree().release());
  auto markers = map.makeRootVoxelMarkers(ros::Time(42));
  ASSERT_EQ(3u, markers.markers.size());
  const auto &ram = markers.markers[0], &disk = markers.markers[1];
  EXPECT_EQ(24u, ram.points.size()); EXPECT_EQ(24u, disk.points.size());
  EXPECT_FLOAT_EQ(1, ram.color.r); EXPECT_FLOAT_EQ(1, ram.color.g); EXPECT_FLOAT_EQ(0, ram.color.b);
  EXPECT_FLOAT_EQ(1, disk.color.r); EXPECT_FLOAT_EQ(0, disk.color.g); EXPECT_FLOAT_EQ(0, disk.color.b);
  EXPECT_EQ("camera_init", ram.header.frame_id); EXPECT_EQ(ros::Time(42), ram.header.stamp);
  EXPECT_EQ(1u, storage->size()); // Drawing the archived cell must not deserialize its tree.
  EXPECT_EQ("RAM: 1/1 | Disk: 1/1", markers.markers[2].text);
  map.prepareLocalMap(V3D(0.1, 0, 0));
  auto restored = map.makeRootVoxelMarkers(ros::Time(43));
  EXPECT_EQ(48u, restored.markers[0].points.size());
  EXPECT_TRUE(restored.markers[1].points.empty());
  EXPECT_EQ(visualization_msgs::Marker::DELETE, restored.markers[1].action);
  EXPECT_EQ(disk.ns, restored.markers[1].ns); EXPECT_EQ(disk.id, restored.markers[1].id);
}

TEST_F(VoxelCacheTest, GreenWindowMatchesCacheGeometryAndDisappearsWithoutSliding)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  VoxelMapManager map(c, empty, std::make_unique<VoxelDiskCache>(directory.string()));
  map.prepareLocalMap(V3D(1.25, -2.5, 0.5));
  auto window = map.makeMapWindowMarker(ros::Time(42));
  ASSERT_EQ(24u, window.points.size());
  EXPECT_FLOAT_EQ(0, window.color.r); EXPECT_FLOAT_EQ(1, window.color.g); EXPECT_FLOAT_EQ(0, window.color.b);
  EXPECT_DOUBLE_EQ(-0.75, window.points[0].x);
  EXPECT_DOUBLE_EQ(-4.5, window.points[0].y);
  EXPECT_DOUBLE_EQ(-1.5, window.points[0].z);
  for (const auto &point : window.points)
  {
    EXPECT_TRUE(point.x == -0.75 || point.x == 3.25);
    EXPECT_TRUE(point.y == -4.5 || point.y == -0.5);
    EXPECT_TRUE(point.z == -1.5 || point.z == 2.5);
  }
  map.config_setting_.map_sliding_en = false;
  EXPECT_EQ(visualization_msgs::Marker::DELETE, map.makeMapWindowMarker(ros::Time(43)).action);
}

TEST_F(VoxelCacheTest, VisualizationLimitKeepsNearestCellsAndReportsTotal)
{
  auto c = config(false);
  c.max_root_voxels = 1;
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  VoxelMapManager map(c, empty);
  map.state_.pos_end = V3D::Constant(0.49);
  for (int x : {-4, -2, 0, 1, 2, 3}) map.voxel_map_.emplace(VOXEL_LOCATION(x, 0, 0), makeTree().release());
  auto limited = map.makeRootVoxelMarkers(ros::Time(42));
  ASSERT_EQ(24u, limited.markers[0].points.size());
  for (const auto &point : limited.markers[0].points) EXPECT_TRUE(point.x == 0 || point.x == 1);
  EXPECT_EQ("RAM: 1/6 | Disk: 0/0", limited.markers[2].text);
  map.config_setting_.max_root_voxels = 0;
  auto all = map.makeRootVoxelMarkers(ros::Time(43));
  EXPECT_EQ(6u * 24u, all.markers[0].points.size());
}

TEST_F(VoxelCacheTest, FailedWriteRetainsResidentVoxel)
{
  auto c = config();
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> empty;
  auto cache = std::make_unique<VoxelDiskCache>(directory.string());
  VoxelMapManager map(c, empty, std::move(cache));
  const VOXEL_LOCATION key(20, 0, 0);
  map.voxel_map_.emplace(key, makeTree().release());
  // Simulate a write failure with the process file-size limit, without filling a real disk.
  struct rlimit old_limit;
  ASSERT_EQ(0, getrlimit(RLIMIT_FSIZE, &old_limit));
  struct rlimit limited = old_limit; limited.rlim_cur = 0;
  auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
  ASSERT_EQ(0, setrlimit(RLIMIT_FSIZE, &limited));
  EXPECT_THROW(map.prepareLocalMap(V3D::Zero()), VoxelCacheError);
  EXPECT_EQ(1u, map.voxel_map_.count(key));
  EXPECT_EQ(0, setrlimit(RLIMIT_FSIZE, &old_limit));
  std::signal(SIGXFSZ, old_handler);
}
} // namespace

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
