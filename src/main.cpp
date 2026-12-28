#include "LIVMapper.h"

int main(int argc, char **argv)
{
  ros::init(argc, argv, "laserMapping");
  ros::NodeHandle nh;
  image_transport::ImageTransport it(nh);
  try
  {
    LIVMapper mapper(nh);
    mapper.initializeSubscribersAndPublishers(nh, it);
    mapper.run();
  }
  catch (const std::exception &error)
  {
    ROS_FATAL_STREAM("Mapping stopped: " << error.what());
    return 1;
  }
  return 0;
}
