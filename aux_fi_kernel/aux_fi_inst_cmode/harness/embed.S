.section .rodata
.balign 64
.global input_data
.type input_data,@object
input_data:
.incbin "input.bin"
.size input_data,.-input_data
