set script_dir    [file dirname [info script]]
set project_name  "split_wrap_proj"
set solution_name "sol_200mhz"
set part          "xck26-sfvc784-2LV-c"
set clock_period  "5ns"

cd $script_dir

if {[file exists $project_name]} {
    file delete -force $project_name
}

open_project $project_name
set_top smolvlm2_decoder_split_wrapper

add_files ../src/decoder_split_kernels.cpp \
    -cflags "-I../src -O2 -std=c++14"
add_files ../src/decoder_split_wrapper.cpp \
    -cflags "-I../src -O2 -std=c++14"

open_solution $solution_name -flow_target vitis
set_part $part
create_clock -period $clock_period -name default

config_interface -m_axi_addr64
config_compile -pipeline_style flp
config_array_partition -complete_threshold 0

csynth_design
export_design -flow syn -rtl verilog -format xo \
    -output "smolvlm2_decoder_split_wrapper.xo"
close_project
