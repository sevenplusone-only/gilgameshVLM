set project_name  "smolvlm2_lmhead_proj"
set solution_name "sol_200mhz"
set part          "xck26-sfvc784-2LV-c"
set clock_period  "5ns"
set tb_file       "../tb/lmhead_tb.cpp"

if {[file exists $project_name]} {
    file delete -force $project_name
}

open_project $project_name
set_top smolvlm2_lmhead_kernel

add_files ../src/lmhead_kernel.cpp \
    -cflags "-I../src -O2 -std=c++14"

add_files -tb $tb_file \
    -cflags "-I../src -O2 -std=c++14"

open_solution $solution_name -flow_target vitis
set_part $part
create_clock -period $clock_period -name default

config_interface -m_axi_addr64
config_compile -pipeline_style flp
config_dataflow -strict_mode error

csim_design -clean -O
csynth_design

export_design -flow syn -rtl verilog \
    -format xo \
    -output "smolvlm2_lmhead.xo"

puts "============================================================"
puts "  HLS synthesis complete."
puts "  XO file: smolvlm2_lmhead.xo"
puts "============================================================"

close_project
