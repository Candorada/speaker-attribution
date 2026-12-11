cmake_minimum_required(VERSION 3.16)
project(PhoneV3Native LANGUAGES CXX)

set(core "${CMAKE_CURRENT_LIST_DIR}/../Packages/SpeakerAttribution/Sources/SpeakerCore")
add_library(speaker_core SHARED
  "${core}/SpeakerCore.cpp"
  "${core}/Model.cpp"
  "${core}/Sequence.cpp"
  "${core}/LegacySequence.cpp")
target_include_directories(speaker_core PRIVATE "${core}/include")
target_compile_features(speaker_core PRIVATE cxx_std_17)
set_target_properties(speaker_core PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(MSVC)
  target_compile_options(speaker_core PRIVATE /utf-8)
endif()
