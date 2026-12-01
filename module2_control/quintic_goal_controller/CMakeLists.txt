cmake_minimum_required(VERSION 3.16)
project(quintic_goal_controller)

if(CMAKE_CXX_COMPILER_ID MATCHES "(GNU|Clang)")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(DEPS
  controller_interface
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  realtime_tools
  std_msgs
)
find_package(ament_cmake REQUIRED)
foreach(dep IN ITEMS ${DEPS})
  find_package(${dep} REQUIRED)
endforeach()

add_library(quintic_goal_controller SHARED src/quintic_goal_controller.cpp)
target_compile_features(quintic_goal_controller PUBLIC cxx_std_17)
target_include_directories(quintic_goal_controller PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/quintic_goal_controller>
)
target_link_libraries(quintic_goal_controller PUBLIC
  controller_interface::controller_interface
  hardware_interface::hardware_interface
  pluginlib::pluginlib
  rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle
  realtime_tools::realtime_tools
  ${std_msgs_TARGETS}
)

# Tell pluginlib this library provides a controller_interface plugin.
pluginlib_export_plugin_description_file(controller_interface quintic_goal_controller.xml)

install(DIRECTORY include/ DESTINATION include/quintic_goal_controller)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(TARGETS quintic_goal_controller
  EXPORT export_quintic_goal_controller
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
ament_export_targets(export_quintic_goal_controller HAS_LIBRARY_TARGET)
ament_export_dependencies(${DEPS})
ament_package()
