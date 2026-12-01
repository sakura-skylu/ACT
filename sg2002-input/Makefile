CROSS_COMPILE ?= riscv64-unknown-linux-musl-
CC = $(CROSS_COMPILE)gcc
SDK_INCLUDE ?= recovered
SDK_LIB ?= recovered

CFLAGS ?= -O3 -Wall -Wextra -Werror

act_packed_bench: act_packed_bench.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -pthread -I"$(SDK_INCLUDE)" $< \
		$(LDFLAGS) -L"$(SDK_LIB)" -Wl,-rpath-link,"$(SDK_LIB)" -lcviruntime -o $@
