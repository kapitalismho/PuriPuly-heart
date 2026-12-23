cmake_minimum_required(VERSION 3.21)
project(puripuly_hosts LANGUAGES CXX RC)

set(PURIPULY_VERSION "0.0.0" CACHE STRING "Product version")
string(REPLACE "." "," PURIPULY_VERSION_NUMBER "${PURIPULY_VERSION}.0")
get_filename_component(PURIPULY_APP_ICON
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/puripuly_heart/data/icons/icon.ico"
    ABSOLUTE
)

function(add_host NAME DESCRIPTION)
  set(HOST_NAME "${NAME}")
  set(HOST_DESCRIPTION "${DESCRIPTION}")
  configure_file(host.rc.in "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.rc" @ONLY)
  add_executable(${NAME} main.cpp "${CMAKE_CURRENT_BINARY_DIR}/${NAME}.rc" host.manifest)
  target_compile_features(${NAME} PRIVATE cxx_std_17)
  target_compile_definitions(${NAME} PRIVATE UNICODE _UNICODE NOMINMAX)
  target_compile_options(${NAME} PRIVATE /W4 /WX)
endfunction()

add_host(PuriPulyHeartCore "PuriPuly <3 Core")
set_target_properties(PuriPulyHeartCore PROPERTIES WIN32_EXECUTABLE TRUE)
add_host(puripuly "PuriPuly <3 CLI")
target_compile_definitions(puripuly PRIVATE PURIPULY_CLI)
