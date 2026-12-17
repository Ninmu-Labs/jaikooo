cmake_minimum_required(VERSION 3.21)
project(jaikooo-chat VERSION 2.11.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Qt6 REQUIRED COMPONENTS Core Gui Network Qml Quick QuickControls2 DBus Test)

# Everything but main.cpp, shared by the app and the tests, so each source
# compiles once and a new file in src/ needs no line here.
file(GLOB jaikooo-chat_sources CONFIGURE_DEPENDS src/*.cpp src/*.h)
list(REMOVE_ITEM jaikooo-chat_sources ${CMAKE_SOURCE_DIR}/src/main.cpp)
add_library(jaikooo-chat_core STATIC ${jaikooo-chat_sources})
target_include_directories(jaikooo-chat_core PUBLIC src)
target_link_libraries(jaikooo-chat_core PUBLIC
  Qt6::Core Qt6::Gui Qt6::Network Qt6::Qml Qt6::Quick Qt6::QuickControls2 Qt6::DBus)
target_compile_options(jaikooo-chat_core PUBLIC -Wall -Wextra)

add_executable(jaikooo-chat src/main.cpp src/resources.qrc)
target_compile_definitions(jaikooo-chat PRIVATE CHAT_VERSION="${PROJECT_VERSION}")
target_link_libraries(jaikooo-chat PRIVATE jaikooo-chat_core)

# The tests load the real Main.qml, so they carry the resources too.
enable_testing()
add_executable(jaikooo-chat_tests tests/jaikooo-chat_tests.cpp src/resources.qrc)
target_link_libraries(jaikooo-chat_tests PRIVATE jaikooo-chat_core Qt6::Test)
add_test(NAME jaikooo-chat_tests COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tests/mock.py
         $<TARGET_FILE:jaikooo-chat_tests> $<TARGET_FILE:jaikooo-chat>)

include(GNUInstallDirs)
install(TARGETS jaikooo-chat RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ../jaikooo.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
install(FILES ../jaikooo.svg DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/scalable/apps)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/jaikooo-omarchy)
