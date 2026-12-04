# Adds the dma_probe executable to a Baremetal-IDE build. build.sh passes this file as CMAKE_PROJECT_INCLUDE
# together with:
#   DMA_PROBE_GEN          directory holding dma_probe_programs.h (gen_program.py --out)
#   ATLAS_MLIR_RUNTIME     atlas-mlir runtime/ (atlas_host.c, atlas_host.h)
#   DMA_PROBE_PMU_INCLUDE  directory of tile_pmu_platform.h for the target image (empty: no PMU)
#   DMA_PROBE_PLATFORM_DIR TL100 CHIP route only: chip_platform.py's platform/ (crt0.S, trap.S, chip.ld,
#                          archives.cmake). The target is then built the way atlas-mlir's deployment_link
#                          builds a deployment chip.elf: glossy's crt0.S and trap.S replaced, the platform
#                          linker script swapped for chip.ld, the deployment compile options, --gc-sections.
#   DMA_PROBE_IDE          the Baremetal-IDE checkout (CHIP route)
#   DMA_PROBE_DEFINES      extra compile definitions, ;-separated
#   DMA_PROBE_MAP          linker map output path
# The target is added once, at the end of the top-level directory, after glossy is defined.
if(NOT DMA_PROBE_ADD_NOW)
  get_property(dma_probe_scheduled GLOBAL PROPERTY DMA_PROBE_SCHEDULED)
  if(NOT dma_probe_scheduled)
    set_property(GLOBAL PROPERTY DMA_PROBE_SCHEDULED ON)
    if(DMA_PROBE_PLATFORM_DIR)
      include("${DMA_PROBE_PLATFORM_DIR}/archives.cmake")   # deterministic archives, as deployments set them
    endif()
    # Deferred arguments are evaluated when the call runs, so bake this file's path in now.
    cmake_language(EVAL CODE "
      cmake_language(DEFER DIRECTORY \"${CMAKE_SOURCE_DIR}\" CALL set DMA_PROBE_ADD_NOW ON)
      cmake_language(DEFER DIRECTORY \"${CMAKE_SOURCE_DIR}\" CALL include \"${CMAKE_CURRENT_LIST_FILE}\")")
  endif()
  return()
endif()
if(DMA_PROBE_PLATFORM_DIR)
  foreach(member startup/crt0.S trap/trap.S)
    get_filename_component(name "${member}" NAME)
    set_source_files_properties("${DMA_PROBE_IDE}/glossy/src/${member}" TARGET_DIRECTORY glossy
                                PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(glossy PRIVATE "${DMA_PROBE_PLATFORM_DIR}/${name}")
  endforeach()
  get_directory_property(dma_probe_link_options LINK_OPTIONS)
  list(REMOVE_ITEM dma_probe_link_options -T "${LINKER_SCRIPT}")
  set_directory_properties(PROPERTIES LINK_OPTIONS "${dma_probe_link_options}")
endif()
add_executable(dma_probe "${CMAKE_CURRENT_LIST_DIR}/probe.c" "${ATLAS_MLIR_RUNTIME}/atlas_host.c")
target_include_directories(dma_probe PRIVATE "${DMA_PROBE_GEN}" "${ATLAS_MLIR_RUNTIME}")
if(DMA_PROBE_PMU_INCLUDE)
  target_include_directories(dma_probe PRIVATE "${DMA_PROBE_PMU_INCLUDE}")
else()
  target_compile_definitions(dma_probe PRIVATE DMA_PROBE_PMU=0)
endif()
if(DMA_PROBE_DEFINES)
  target_compile_definitions(dma_probe PRIVATE ${DMA_PROBE_DEFINES})
endif()
target_compile_options(dma_probe PRIVATE -Wall -Wextra)
if(DMA_PROBE_PLATFORM_DIR)
  # deployment_link.objects compile options for every deployment object
  target_compile_options(dma_probe PRIVATE -Os -ffunction-sections -fdata-sections -fstack-usage
    -fcallgraph-info=su -fno-fast-math -ffp-contract=off -frounding-math -DATLAS_IMAGE_SECTIONS)
  target_link_libraries(dma_probe PRIVATE -Wl,--whole-archive glossy -Wl,--no-whole-archive m)
  target_link_options(dma_probe PRIVATE "-T${DMA_PROBE_PLATFORM_DIR}/chip.ld" -Wl,--gc-sections)
else()
  target_compile_options(dma_probe PRIVATE -O2)
  target_link_libraries(dma_probe PRIVATE -Wl,--whole-archive glossy -Wl,--no-whole-archive)
endif()
if(DMA_PROBE_MAP)
  target_link_options(dma_probe PRIVATE "-Wl,-Map,${DMA_PROBE_MAP}")
endif()
