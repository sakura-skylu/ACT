CROSS_COMPILE ?= /opt/codex/work/sg2002-act-20261109/host-tools/gcc/riscv64-linux-musl-x86_64/bin/riscv64-unknown-linux-musl-
CC = $(CROSS_COMPILE)gcc
SDK_INCLUDE ?= ../recovered
SDK_LIB ?= ../recovered

CFLAGS ?= -O3 -Wall -Wextra -Werror -std=c11

all: act_e2e_infer

act_e2e_infer: act_e2e_infer.c third_party/stb_image.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -I"$(SDK_INCLUDE)" act_e2e_infer.c \
		$(LDFLAGS) -L"$(SDK_LIB)" -Wl,-rpath-link,"$(SDK_LIB)" -lcviruntime -lm -o $@

clean:
	rm -f act_e2e_infer
