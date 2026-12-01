CROSS_COMPILE ?= riscv64-unknown-linux-musl-
CC = $(CROSS_COMPILE)gcc
STRIP = $(CROSS_COMPILE)strip
SDK_INCLUDE ?= third_party/cviruntime
SDK_LIB ?= ../../sg2002-input/recovered

CFLAGS ?= -O3 -Wall -Wextra -Werror -std=c11

.PHONY: all clean strip

all: act_e2e_infer act_packed_bench

act_e2e_infer: act_e2e_infer.c third_party/stb_image.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -pthread -I"$(SDK_INCLUDE)" act_e2e_infer.c \
		$(LDFLAGS) -L"$(SDK_LIB)" -Wl,-rpath-link,"$(SDK_LIB)" -lcviruntime -lm -o $@

act_packed_bench: act_packed_bench.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -pthread -I"$(SDK_INCLUDE)" act_packed_bench.c \
		$(LDFLAGS) -L"$(SDK_LIB)" -Wl,-rpath-link,"$(SDK_LIB)" -lcviruntime -o $@

strip: all
	$(STRIP) act_e2e_infer act_packed_bench

clean:
	rm -f act_e2e_infer act_packed_bench
