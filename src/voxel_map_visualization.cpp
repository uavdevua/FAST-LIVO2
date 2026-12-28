#include "voxel_map.h"

#include <algorithm>
#include <sstream>
#include <tuple>

namespace
{
visualization_msgs::Marker marker(const std::string &name, int type, const ros::Time &stamp)
{
  visualization_msgs::Marker result;
  result.header.frame_id = "camera_init";
  result.header.stamp = stamp;
  result.ns = name;
  result.id = 0;
  result.type = type;
  result.action = visualization_msgs::Marker::ADD;
  result.pose.orientation.w = 1;
  result.color.a = 1;
  return result;
}

void applyStyle(visualization_msgs::Marker &out, const MapMarkerStyle &style)
{
  out.scale.x = style.line_width;
  out.color.r = style.color[0];
  out.color.g = style.color[1];
  out.color.b = style.color[2];
  out.color.a = style.color[3];
}

void appendBox(visualization_msgs::Marker &out, const V3D &center, double side)
{
  geometry_msgs::Point corners[8];
  for (int i = 0; i < 8; ++i)
  {
    corners[i].x = center.x() + ((i & 1) ? 0.5 : -0.5) * side;
    corners[i].y = center.y() + ((i & 2) ? 0.5 : -0.5) * side;
    corners[i].z = center.z() + ((i & 4) ? 0.5 : -0.5) * side;
  }
  for (int i = 0; i < 8; ++i)
    for (int bit : {1, 2, 4})
      if (!(i & bit))
      {
        out.points.push_back(corners[i]);
        out.points.push_back(corners[i | bit]);
      }
}

// Keep a bounded nearest subset while walking the index; never collect a copy
// of every archived location or read any serialized tree for visualization.
class NearestRoots
{
public:
  struct Candidate
  {
    double distance;
    VOXEL_LOCATION key;
    bool operator<(const Candidate &other) const
    {
      return std::tie(distance, key.x, key.y, key.z) < std::tie(other.distance, other.key.x, other.key.y, other.key.z);
    }
  };
  NearestRoots(const V3D &position, double size, size_t limit) : position_(position), size_(size), limit_(limit) {}
  void add(const VOXEL_LOCATION &key)
  {
    const V3D center((key.x + 0.5) * size_, (key.y + 0.5) * size_, (key.z + 0.5) * size_);
    Candidate candidate{(center - position_).squaredNorm(), key};
    if (!limit_) candidates.push_back(candidate);
    else if (candidates.size() < limit_)
    {
      candidates.push_back(candidate);
      std::push_heap(candidates.begin(), candidates.end());
    }
    else if (candidate < candidates.front())
    {
      std::pop_heap(candidates.begin(), candidates.end());
      candidates.back() = candidate;
      std::push_heap(candidates.begin(), candidates.end());
    }
  }
  std::vector<Candidate> candidates;

private:
  V3D position_;
  double size_;
  size_t limit_;
};

void drawRoots(visualization_msgs::Marker &out, const NearestRoots &roots, double size)
{
  out.points.reserve(roots.candidates.size() * 24);
  for (const auto &candidate : roots.candidates)
  {
    const auto &key = candidate.key;
    appendBox(out, V3D((key.x + 0.5) * size, (key.y + 0.5) * size, (key.z + 0.5) * size), size);
  }
  // Stable namespace/id replaces the whole snapshot; an empty state explicitly
  // deletes its previous marker, including when the last disk voxel is restored.
  if (out.points.empty()) out.action = visualization_msgs::Marker::DELETE;
}
} // namespace

visualization_msgs::Marker VoxelMapManager::makeMapWindowMarker(const ros::Time &stamp) const
{
  auto result = marker("half_map_size", visualization_msgs::Marker::LINE_LIST, stamp);
  applyStyle(result, config_setting_.map_window_style);
  const double size = config_setting_.max_voxel_size_;
  if (!config_setting_.map_sliding_en)
  {
    result.action = visualization_msgs::Marker::DELETE;
    return result;
  }
  V3D center = cache_window_initialized_ ? last_slide_position : state_.pos_end;
  double side = 2.0 * config_setting_.half_map_size * size;
  if (!config_setting_.disk_cache_en)
  {
    // The legacy sliding implementation retains inclusive integer bounds around
    // the last slide position, not a continuously moving geometric cube.
    for (int i = 0; i < 3; ++i)
    {
      float index = last_slide_position[i] / size;
      if (index < 0) index -= 1.f;
      center[i] = (static_cast<int64_t>(index) + 0.5) * size;
    }
    side = (2.0 * config_setting_.half_map_size + 1) * size;
  }
  appendBox(result, center, side);
  return result;
}

visualization_msgs::MarkerArray VoxelMapManager::makeRootVoxelMarkers(const ros::Time &stamp) const
{
  const double size = config_setting_.max_voxel_size_;
  const size_t limit = static_cast<size_t>(config_setting_.max_root_voxels);
  NearestRoots loaded(state_.pos_end, size, limit), archived(state_.pos_end, size, limit);
  for (const auto &entry : voxel_map_) loaded.add(entry.first);
  if (disk_cache_) disk_cache_->forEachLocation([&](const VOXEL_LOCATION &key) { archived.add(key); });

  visualization_msgs::MarkerArray result;
  result.markers.reserve(3);
  auto ram = marker("root_voxels_ram", visualization_msgs::Marker::LINE_LIST, stamp);
  applyStyle(ram, config_setting_.loaded_voxels_style);
  drawRoots(ram, loaded, size);
  result.markers.push_back(std::move(ram));
  auto disk = marker("root_voxels_disk", visualization_msgs::Marker::LINE_LIST, stamp);
  applyStyle(disk, config_setting_.unloaded_voxels_style);
  drawRoots(disk, archived, size);
  result.markers.push_back(std::move(disk));

  auto status = marker("root_voxels_status", visualization_msgs::Marker::TEXT_VIEW_FACING, stamp);
  status.pose.position.x = state_.pos_end.x();
  status.pose.position.y = state_.pos_end.y();
  status.pose.position.z = state_.pos_end.z() + 2 * size;
  status.scale.z = std::max(0.5, size);
  status.color.r = status.color.g = status.color.b = 1;
  std::ostringstream text;
  text << "RAM: " << loaded.candidates.size() << "/" << voxel_map_.size()
       << " | Disk: " << archived.candidates.size() << "/" << (disk_cache_ ? disk_cache_->size() : 0);
  status.text = text.str();
  result.markers.push_back(std::move(status));
  return result;
}

void VoxelMapManager::publishMapDebug()
{
  const bool window = config_setting_.pub_map_window_en && map_window_pub_ && map_window_pub_.getNumSubscribers();
  const bool roots = config_setting_.pub_root_voxels_en && root_voxels_pub_ && root_voxels_pub_.getNumSubscribers();
  if (!window && !roots) return;
  const auto now = ros::WallTime::now();
  if (!last_map_debug_publish_.isZero() && (now - last_map_debug_publish_).toSec() < config_setting_.map_debug_publish_period) return;
  last_map_debug_publish_ = now;
  const auto stamp = ros::Time::now();
  if (window) map_window_pub_.publish(makeMapWindowMarker(stamp));
  if (roots) root_voxels_pub_.publish(makeRootVoxelMarkers(stamp));
}
