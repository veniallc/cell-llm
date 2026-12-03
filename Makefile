SPU_CC      ?= spu-gcc
SPU_SIZE    ?= spu-size
PPE_CC      ?= gcc
LIBSPE2_INC ?= /usr/include
LIBSPE2_LIB ?= /usr/lib

all: spu/cell_llm_spu.elf cell-llm

spu/cell_llm_spu.elf: spu/cell_llm_spu.c include/cell_llm_ipc.h
	$(SPU_CC) -O3 -std=c11 -Wall -Wextra spu/cell_llm_spu.c -o $@
	$(SPU_SIZE) $@

cell-llm: ppe/cell_llm.c ppe/cell_llm_web.h include/cell_llm_ipc.h
	$(PPE_CC) -O3 -mcpu=cell -maltivec -ffast-math -std=gnu11 -Wall -Wextra \
		-DUSE_CELL_SPE -I$(LIBSPE2_INC) ppe/cell_llm.c \
		-L$(LIBSPE2_LIB) -Wl,-rpath,$(LIBSPE2_LIB) -lspe2 -lpthread -lm -o $@

host-test: ppe/cell_llm.c ppe/cell_llm_web.h include/cell_llm_ipc.h
	gcc -O3 -std=gnu11 -Wall -Wextra ppe/cell_llm.c -lm -o cell-llm-host

convert_cellq4: tools/convert_cellq4.c include/cell_llm_ipc.h
	gcc -O3 -std=c11 -Wall -Wextra tools/convert_cellq4.c -lm -o convert_cellq4

clean:
	rm -f spu/cell_llm_spu.elf cell-llm cell-llm-host convert_cellq4
