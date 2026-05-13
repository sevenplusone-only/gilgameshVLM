set script_dir    [file dirname [info script]]
set project_name  "rn_csim_proj"
set solution_name "sol_csim"
set part          "xck26-sfvc784-2LV-c"
set clock_period  "5ns"

cd $script_dir

if {[file exists $project_name]} {
    file delete -force $project_name
}

open_project $project_name
set_top smolvlm2_residual_norm_compact_core

add_files ../src/decoder_split_kernels.cpp \
    -cflags "-I../src -O2 -std=c++14"
add_files -tb ../tb/residual_norm_tb.cpp \
    -cflags "-I../src -I../tb -O2 -std=c++14"

open_solution $solution_name -flow_target vitis
set_part $part
create_clock -period $clock_period -name default

config_interface -m_axi_addr64
config_compile -pipeline_style flp
config_array_partition -complete_threshold 0

csim_design -clean -O
close_project
