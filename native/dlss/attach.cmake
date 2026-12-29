# Add one target to the pinned upstream build without changing the checkout.
function(face_studio_worker)
    add_executable(FaceStudioNR "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/main.cpp"
        src/GpuPreference.cpp src/NeuralPreflightProbe.cpp src/NeuralSettings.cpp)
    target_link_libraries(FaceStudioNR PRIVATE player_media player_render player_neural
        dlss_video_player_shipped_code)
    dlss_video_player_harden(FaceStudioNR)
endfunction()
cmake_language(DEFER CALL face_studio_worker)
