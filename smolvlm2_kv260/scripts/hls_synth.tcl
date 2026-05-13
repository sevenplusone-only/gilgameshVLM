set project_name  "smolvlm2_decoder_core_proj"
set solution_name "sol_200mhz"
set part          "xck26-sfvc784-2LV-c"
set clock_period  "5ns"
set tb_file       "../tb/decoder_tb.cpp"

if {[file exists $project_name]} {
    file delete -force $project_name
}

open_project $project_name
set_top smolvlm2_decoder_core

add_files ../src/decoder_kernel.cpp \
    -cflags "-I../src -O2 -std=c++14"

add_files -tb $tb_file \
    -cflags "-I../src -O2 -std=c++14"

open_solution $solution_name -flow_target vitis
set_part $part
create_clock -period $clock_period -name default

config_interface -m_axi_addr64
config_compile -pipeline_style flp
config_dataflow -strict_mode error
config_array_partition -complete_threshold 0

csim_design -clean -O
csynth_design

set rpt_dir "${project_name}/${solution_name}/syn/report"
if {[file exists "${rpt_dir}/smolvlm2_decoder_core_csynth.rpt"]} {
    set fp [open "${rpt_dir}/smolvlm2_decoder_core_csynth.rpt" r]
    set content [read $fp]
    close $fp
    foreach line [split $content "\n"] {
        if {[regexp {DSP|BRAM|URAM|LUT|FF|Timing} $line]} {
            puts "  [string trim $line]"
        }
    }
}

export_design -flow syn -rtl verilog \
    -format xo \
    -output "smolvlm2_decoder_core.xo"

puts "============================================================"
puts "  HLS synthesis complete."
puts "  XO file: smolvlm2_decoder_core.xo"
puts "============================================================"

close_project
