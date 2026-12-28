#ifndef FAST_LIVO_VOXEL_CACHE_H
#define FAST_LIVO_VOXEL_CACHE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class VOXEL_LOCATION;
class VoxelOctoTree;

class VoxelCacheError : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
};

// Single-session cache. Construction locks and clears only the supplied directory.
// Mapping uses ROOT_DIR/Log/voxel_cache; a path is accepted here for isolated tests.
class VoxelDiskCache
{
public:
  explicit VoxelDiskCache(const std::string &directory);
  ~VoxelDiskCache();
  VoxelDiskCache(const VoxelDiskCache &) = delete;
  VoxelDiskCache &operator=(const VoxelDiskCache &) = delete;

  void store(const VOXEL_LOCATION &location, const VoxelOctoTree &tree);
  std::unique_ptr<VoxelOctoTree> take(const VOXEL_LOCATION &location);
  std::vector<VOXEL_LOCATION> locationsInBox(const VOXEL_LOCATION &minimum, const VOXEL_LOCATION &maximum) const;
  void forEachLocation(const std::function<void(const VOXEL_LOCATION &)> &visitor) const;
  std::size_t size() const;
  std::uint64_t fileBytes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif
