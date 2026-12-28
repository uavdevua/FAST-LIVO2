#include "voxel_map.h"

#include <boost/crc.hpp>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <map>
#include <sys/file.h>
#include <type_traits>

namespace
{
constexpr uint64_t MAGIC = 0x3145484341435646ULL;
constexpr uint32_t VERSION = 1;
constexpr uint64_t HEADER_BYTES = 8 + 4 + 8 + 3 * 8 + 4;
constexpr int MAX_DEPTH = 64;

struct FileDescriptor
{
  int value = -1;
  ~FileDescriptor() { if (value >= 0) ::close(value); }
};

[[noreturn]] void ioError(const std::string &operation)
{
  throw VoxelCacheError(operation + ": " + std::strerror(errno));
}

void writeAt(int fd, const void *data, size_t bytes, uint64_t offset)
{
  const auto *next = static_cast<const char *>(data);
  while (bytes)
  {
    const ssize_t count = ::pwrite(fd, next, bytes, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) ioError("Writing voxel cache");
    if (count == 0) throw VoxelCacheError("Short write to voxel cache");
    next += count;
    bytes -= count;
    offset += count;
  }
}

void readAt(int fd, void *data, size_t bytes, uint64_t offset)
{
  auto *next = static_cast<char *>(data);
  while (bytes)
  {
    const ssize_t count = ::pread(fd, next, bytes, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) ioError("Reading voxel cache");
    if (count == 0) throw VoxelCacheError("Truncated voxel cache record");
    next += count;
    bytes -= count;
    offset += count;
  }
}

template <typename Archive, typename Point> void pointFields(Archive &a, Point &p)
{
  a(p.point_b); a(p.point_i); a(p.point_w); a(p.var_nostate);
  a(p.body_var); a(p.var); a(p.point_crossmat); a(p.normal);
}

// Serialize coefficients, never Eigen object layouts, vector internals or pointers.
class Encoder
{
public:
  std::vector<uint8_t> bytes;

  template <typename T, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
  void operator()(const T &value)
  {
    static_assert(!std::is_same<T, bool>::value, "Use the bool overload");
    const auto *begin = reinterpret_cast<const uint8_t *>(&value);
    bytes.insert(bytes.end(), begin, begin + sizeof(T));
  }
  void operator()(bool value) { (*this)(static_cast<uint8_t>(value)); }
  template <typename T, int Rows, int Cols> void operator()(const Eigen::Matrix<T, Rows, Cols> &value)
  {
    for (int i = 0; i < value.size(); ++i) (*this)(value.data()[i]);
  }
  void operator()(const pointWithVar &point) { pointFields(*this, point); }
  template <typename T> void operator()(const std::vector<T> &values)
  {
    (*this)(static_cast<uint64_t>(values.size()));
    for (const auto &value : values) (*this)(value);
  }
};

class Decoder
{
public:
  explicit Decoder(const std::vector<uint8_t> &bytes) : bytes_(bytes) {}
  size_t remaining() const { return bytes_.size() - cursor_; }

  template <typename T, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
  void operator()(T &value)
  {
    static_assert(!std::is_same<T, bool>::value, "Use the bool overload");
    if (remaining() < sizeof(T)) throw VoxelCacheError("Truncated voxel tree");
    std::memcpy(&value, bytes_.data() + cursor_, sizeof(T));
    cursor_ += sizeof(T);
  }
  void operator()(bool &value)
  {
    uint8_t raw;
    (*this)(raw);
    if (raw > 1) throw VoxelCacheError("Invalid boolean in voxel tree");
    value = raw != 0;
  }
  template <typename T, int Rows, int Cols> void operator()(Eigen::Matrix<T, Rows, Cols> &value)
  {
    for (int i = 0; i < value.size(); ++i) (*this)(value.data()[i]);
  }
  void operator()(pointWithVar &point) { pointFields(*this, point); }
  template <typename T> void operator()(std::vector<T> &values)
  {
    uint64_t count;
    (*this)(count);
    // A point has four 3-vectors and four 3x3 matrices: 48 doubles.
    constexpr size_t item_bytes = std::is_same<T, pointWithVar>::value ? 48 * sizeof(double) : sizeof(T);
    if (count > remaining() / item_bytes) throw VoxelCacheError("Invalid array length in voxel tree");
    values.resize(static_cast<size_t>(count));
    for (auto &value : values) (*this)(value);
  }

private:
  const std::vector<uint8_t> &bytes_;
  size_t cursor_ = 0;
};

template <typename Archive, typename Plane> void planeFields(Archive &a, Plane &p)
{
  a(p.center_); a(p.normal_); a(p.y_normal_); a(p.x_normal_);
  a(p.covariance_); a(p.plane_var_); a(p.radius_);
  a(p.min_eigen_value_); a(p.mid_eigen_value_); a(p.max_eigen_value_);
  a(p.d_); a(p.points_size_); a(p.is_plane_); a(p.is_init_); a(p.id_); a(p.is_update_);
}

template <typename Archive, typename Node> void nodeFields(Archive &a, Node &n)
{
  a(n.layer_); a(n.octo_state_);
  for (int i = 0; i < 3; ++i) a(n.voxel_center_[i]);
  a(n.layer_init_num_); a(n.quater_length_); a(n.planer_threshold_);
  a(n.points_size_threshold_); a(n.update_size_threshold_); a(n.max_points_num_);
  a(n.max_layer_); a(n.new_points_); a(n.init_octo_); a(n.update_enable_);
  planeFields(a, *n.plane_ptr_);
  a(n.temp_points_);
}

void encodeTree(Encoder &out, const VoxelOctoTree &node, int depth = 0)
{
  if (depth > MAX_DEPTH) throw VoxelCacheError("Voxel tree exceeds supported depth");
  nodeFields(out, node);
  uint8_t mask = 0;
  for (int i = 0; i < 8; ++i) if (node.leaves_[i]) mask |= (1u << i);
  out(mask);
  for (int i = 0; i < 8; ++i) if (node.leaves_[i]) encodeTree(out, *node.leaves_[i], depth + 1);
}

std::unique_ptr<VoxelOctoTree> decodeTree(Decoder &in, int depth = 0)
{
  if (depth > MAX_DEPTH) throw VoxelCacheError("Voxel tree exceeds supported depth");
  auto node = std::make_unique<VoxelOctoTree>(0, depth, 0, 0, 0.f);
  nodeFields(in, *node);
  if (node->layer_ != depth || node->max_layer_ < depth || node->max_layer_ > MAX_DEPTH ||
      node->points_size_threshold_ < 0 || node->max_points_num_ < 0 ||
      node->layer_init_num_.size() <= static_cast<size_t>(node->max_layer_))
    throw VoxelCacheError("Invalid voxel tree metadata");
  uint8_t mask;
  in(mask);
  if (mask && depth == node->max_layer_) throw VoxelCacheError("Unexpected voxel children");
  for (int i = 0; i < 8; ++i) if (mask & (1u << i)) node->leaves_[i] = decodeTree(in, depth + 1).release();
  return node;
}

uint32_t checksum(const std::vector<uint8_t> &bytes)
{
  boost::crc_32_type crc;
  crc.process_bytes(bytes.data(), bytes.size());
  return crc.checksum();
}
} // namespace

struct VoxelDiskCache::Impl
{
  struct Record { uint64_t offset, capacity; };
  FileDescriptor lock, file;
  // Index by x first to avoid scanning the entire archived map for each window.
  std::map<int64_t, std::unordered_map<VOXEL_LOCATION, Record>> records;
  std::multimap<uint64_t, uint64_t> free_slots; // capacity -> offset
  size_t count = 0;
  uint64_t file_end = 0;

  explicit Impl(const std::string &directory)
  {
    namespace fs = std::filesystem;
    const fs::path path = fs::path(directory).lexically_normal();
    if (path.empty() || path == path.root_path()) throw VoxelCacheError("Invalid voxel cache directory");
    fs::create_directories(path.parent_path());
    // The lock lives outside the cleared directory and remains locked for the session.
    const std::string lock_path = path.string() + ".lock";
    lock.value = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock.value < 0) ioError("Opening voxel cache lock");
    if (::flock(lock.value, LOCK_EX | LOCK_NB) != 0) ioError("Voxel cache is already in use");
    if (fs::is_symlink(fs::symlink_status(path))) throw VoxelCacheError("Voxel cache directory must not be a symlink");
    fs::create_directories(path);
    for (const auto &entry : fs::directory_iterator(path)) fs::remove_all(entry.path());
    const auto filename = path / "voxels.bin";
    file.value = ::open(filename.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (file.value < 0) ioError("Creating voxel cache file");
  }
};

VoxelDiskCache::VoxelDiskCache(const std::string &directory)
{
  static_assert(sizeof(int) == 4 && sizeof(double) == 8 && sizeof(float) == 4, "Unsupported cache scalar sizes");
  try { impl_ = std::make_unique<Impl>(directory); }
  catch (const std::filesystem::filesystem_error &error) { throw VoxelCacheError(error.what()); }
}

VoxelDiskCache::~VoxelDiskCache() = default;

void VoxelDiskCache::store(const VOXEL_LOCATION &location, const VoxelOctoTree &tree)
{
  auto &column = impl_->records[location.x];
  if (column.count(location)) throw VoxelCacheError("Attempt to overwrite an archived voxel without restoring it");
  Encoder payload;
  encodeTree(payload, tree);
  Encoder header;
  header(MAGIC); header(VERSION); header(static_cast<uint64_t>(payload.bytes.size()));
  header(location.x); header(location.y); header(location.z); header(checksum(payload.bytes));
  const uint64_t needed = header.bytes.size() + payload.bytes.size();
  if (needed > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - impl_->file_end)
    throw VoxelCacheError("Voxel cache file is too large");
  Impl::Record record{impl_->file_end, needed};
  auto slot = impl_->free_slots.lower_bound(needed);
  if (slot != impl_->free_slots.end()) record = {slot->second, slot->first};
  // Complete both writes before publishing the index or releasing the RAM tree.
  writeAt(impl_->file.value, header.bytes.data(), header.bytes.size(), record.offset);
  writeAt(impl_->file.value, payload.bytes.data(), payload.bytes.size(), record.offset + HEADER_BYTES);
  column.emplace(location, record);
  if (slot != impl_->free_slots.end()) impl_->free_slots.erase(slot);
  else impl_->file_end += needed;
  ++impl_->count;
}

std::unique_ptr<VoxelOctoTree> VoxelDiskCache::take(const VOXEL_LOCATION &location)
{
  auto column = impl_->records.find(location.x);
  if (column == impl_->records.end()) return nullptr;
  auto entry = column->second.find(location);
  if (entry == column->second.end()) return nullptr;
  const auto record = entry->second;
  std::vector<uint8_t> header(HEADER_BYTES);
  readAt(impl_->file.value, header.data(), header.size(), record.offset);
  Decoder meta(header);
  uint64_t magic, length;
  uint32_t version, expected_crc;
  VOXEL_LOCATION stored;
  meta(magic); meta(version); meta(length); meta(stored.x); meta(stored.y); meta(stored.z); meta(expected_crc);
  if (magic != MAGIC || version != VERSION || !(stored == location) || length > record.capacity - HEADER_BYTES)
    throw VoxelCacheError("Invalid voxel cache record header");
  std::vector<uint8_t> payload(static_cast<size_t>(length));
  readAt(impl_->file.value, payload.data(), payload.size(), record.offset + HEADER_BYTES);
  if (checksum(payload) != expected_crc) throw VoxelCacheError("Voxel cache checksum mismatch");
  Decoder decoder(payload);
  auto tree = decodeTree(decoder);
  if (decoder.remaining()) throw VoxelCacheError("Unexpected bytes after voxel tree");
  impl_->free_slots.emplace(record.capacity, record.offset);
  column->second.erase(entry);
  if (column->second.empty()) impl_->records.erase(column);
  --impl_->count;
  return tree;
}

std::vector<VOXEL_LOCATION> VoxelDiskCache::locationsInBox(const VOXEL_LOCATION &minimum, const VOXEL_LOCATION &maximum) const
{
  std::vector<VOXEL_LOCATION> result;
  for (auto column = impl_->records.lower_bound(minimum.x); column != impl_->records.end() && column->first <= maximum.x; ++column)
    for (const auto &entry : column->second)
      if (entry.first.y >= minimum.y && entry.first.y <= maximum.y && entry.first.z >= minimum.z && entry.first.z <= maximum.z)
        result.push_back(entry.first);
  return result;
}

size_t VoxelDiskCache::size() const { return impl_->count; }
uint64_t VoxelDiskCache::fileBytes() const { return impl_->file_end; }

void VoxelDiskCache::forEachLocation(const std::function<void(const VOXEL_LOCATION &)> &visitor) const
{
  for (const auto &column : impl_->records)
    for (const auto &entry : column.second) visitor(entry.first);
}
