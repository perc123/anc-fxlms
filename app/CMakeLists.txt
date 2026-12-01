cmake_minimum_required(VERSION 3.22)

project(ANC_RIG VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# JUCE lives in a git submodule, pinned to a release tag.
add_subdirectory(JUCE)

juce_add_gui_app(AncRig
    PRODUCT_NAME "ANC Rig"
    COMPANY_NAME "perc123"
    BUNDLE_ID "com.perc123.ancrig"
    MICROPHONE_PERMISSION_ENABLED TRUE
    MICROPHONE_PERMISSION_TEXT "ANC Rig records the error microphone to measure and cancel noise.")

target_sources(AncRig
    PRIVATE
        Source/Main.cpp
        Source/MainComponent.cpp
        Source/RigEngine.cpp)

target_compile_definitions(AncRig
    PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_APPLICATION_NAME_STRING="$<TARGET_PROPERTY:AncRig,JUCE_PRODUCT_NAME>"
        JUCE_APPLICATION_VERSION_STRING="$<TARGET_PROPERTY:AncRig,JUCE_VERSION>")

target_link_libraries(AncRig
    PRIVATE
        juce::juce_audio_utils
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)