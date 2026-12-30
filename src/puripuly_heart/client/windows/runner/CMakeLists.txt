cmake_minimum_required(VERSION 3.14)
project(runner LANGUAGES CXX)

get_filename_component(PURIPULY_APP_ICON
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../data/icons/icon.ico"
  ABSOLUTE
)
configure_file(Runner.rc.in "${CMAKE_CURRENT_BINARY_DIR}/Runner.rc" @ONLY)

# Define the application target. To change its name, change BINARY_NAME in the
# top-level CMakeLists.txt, not the value here, or `flutter run` will no longer
# work.
#
# Any new source files that you add to the application should be added here.
add_executable(${BINARY_NAME} WIN32
  "app_window.cpp"
  "panel.cpp"
  "panel_surface.cpp"
  "steam.cpp"
  "window_lease.cpp"
  "folder_dialog.cpp"
  "frame_pacing.cpp"
  "main.cpp"
  "utils.cpp"
  "${FLUTTER_MANAGED_DIR}/generated_plugin_registrant.cc"
  "${CMAKE_CURRENT_BINARY_DIR}/Runner.rc"
  "runner.exe.manifest"
)

# Apply the standard set of build settings. This can be removed for applications
# that need different build settings.
apply_standard_settings(${BINARY_NAME})
target_compile_features(${BINARY_NAME} PRIVATE cxx_std_20)

# Add preprocessor definitions for the build version.
target_compile_definitions(${BINARY_NAME} PRIVATE "FLUTTER_VERSION=\"${FLUTTER_VERSION}\"")
target_compile_definitions(${BINARY_NAME} PRIVATE "FLUTTER_VERSION_MAJOR=${FLUTTER_VERSION_MAJOR}")
target_compile_definitions(${BINARY_NAME} PRIVATE "FLUTTER_VERSION_MINOR=${FLUTTER_VERSION_MINOR}")
target_compile_definitions(${BINARY_NAME} PRIVATE "FLUTTER_VERSION_PATCH=${FLUTTER_VERSION_PATCH}")
target_compile_definitions(${BINARY_NAME} PRIVATE "FLUTTER_VERSION_BUILD=${FLUTTER_VERSION_BUILD}")

# Disable Windows macros that collide with C++ standard library functions.
target_compile_definitions(${BINARY_NAME} PRIVATE "NOMINMAX")

# Add dependency libraries and include directories. Add any application-specific
# dependencies here.
target_link_libraries(${BINARY_NAME} PRIVATE flutter flutter_wrapper_app)
target_link_libraries(${BINARY_NAME} PRIVATE comctl32 dwmapi shell32 ole32 shlwapi)
get_filename_component(OPENVR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../third_party/openvr" ABSOLUTE)
target_include_directories(${BINARY_NAME} SYSTEM PRIVATE "${OPENVR}")
target_link_libraries(${BINARY_NAME} PRIVATE d3d11 dxgi windowsapp bcrypt)
target_include_directories(${BINARY_NAME} PRIVATE "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")

# Run the Flutter tool portions of the build. This must not be removed.
add_dependencies(${BINARY_NAME} flutter_assemble)
