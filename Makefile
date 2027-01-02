CC      := gcc
AR      := ar
PREFIX  ?= /usr/local
DESTDIR ?=
OMARCHY ?= 1

COMMON_CFLAGS := -std=c23 -D_GNU_SOURCE -DJKO_OMARCHY=$(OMARCHY) -march=znver5 -fPIC -flto=auto -ffunction-sections -fdata-sections -fvisibility=hidden -fno-asynchronous-unwind-tables -fno-unwind-tables -fno-ident -fmerge-all-constants -pthread -Wall -Wextra -Isrc -I/opt/rocm/include
CFLAGS_HOT    := $(COMMON_CFLAGS) -O3
CFLAGS_SIZE   := $(COMMON_CFLAGS) -Oz -fno-ipa-cp-clone
LDFLAGS       := -flto=auto -Wl,--gc-sections -Wl,--build-id=none -Wl,-z,noseparate-code -s -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhsa-runtime64 -lzstd -lm -pthread

BUILD   := build
OBJ     := $(BUILD)/obj
TARGET  := $(BUILD)/jaikooo
BRAID   := $(BUILD)/jaikooo-braid
NANO    := $(BUILD)/jaikooo-nano
GLIMMER := $(BUILD)/jaikooo-glimmer
SHLIB   := $(BUILD)/libjaikooo.so
STLIB   := $(BUILD)/libjaikooo.a
PKGCFG  := $(BUILD)/jaikooo.pc
HSACO0  := $(BUILD)/phase0_kernels.hsaco
HSACO1  := $(BUILD)/qwen4_gemv.hsaco
HSACO2  := $(BUILD)/qwen4_ops.hsaco
HSACO_DS41 := $(BUILD)/ds41_kernels.hsaco
HSACO_NANO := $(BUILD)/nano_kernels.hsaco
HSACO_NANO_ZST := $(BUILD)/nano_kernels.hsaco.zst
HSACO_GLIM := $(BUILD)/glimmer_kernels.hsaco
HSACO_GLIM_ZST := $(BUILD)/glimmer_kernels.hsaco.zst
ASSETS     := $(BUILD)/assets.zst
ASSETS_LIB := $(BUILD)/assets_lib.zst

HOT_SRCS := \
	src/kernels/znver5/ple_lookup_avx512.c

CORE_SIZE_SRCS := \
	src/core/jko_compiler.c \
	src/hal/sys_tune.c \
	src/hal/hsa_kfd.c \
	src/core/gguf.c \
	src/core/jko_assets.c \
	src/core/qwen4_engine.c \
	src/core/inkling2_engine.c \
	src/core/dflash2.c \
	src/core/jko_opt.c \
	src/core/tokenizer.c \
	src/core/vision.c

CLI_SIZE_SRCS := \
	src/main.c \
	src/server/http_server.c \
	src/ui/tui.c

LIB_API_SRCS := \
	src/lib/libjaikooo.c

HOT_OBJS       := $(patsubst src/%.c,$(OBJ)/%.o,$(HOT_SRCS))
CORE_SIZE_OBJS := $(patsubst src/%.c,$(OBJ)/%.o,$(CORE_SIZE_SRCS))
CLI_SIZE_OBJS  := $(patsubst src/%.c,$(OBJ)/%.o,$(CLI_SIZE_SRCS))
LIB_API_OBJS   := $(patsubst src/%.c,$(OBJ)/%.o,$(LIB_API_SRCS))

CLI_OBJS := $(HOT_OBJS) $(CORE_SIZE_OBJS) $(CLI_SIZE_OBJS)
LIB_OBJS := $(HOT_OBJS) $(filter-out $(OBJ)/core/jko_assets.o,$(CORE_SIZE_OBJS)) $(OBJ)/core/jko_assets_lib.o $(LIB_API_OBJS)

.PHONY: all lib braid nano glimmer install omarchy install-omarchy verify-omarchy verify clean test FORCE

all: $(TARGET)

lib: $(SHLIB) $(STLIB) $(PKGCFG)

braid: $(BRAID) $(HSACO0) $(HSACO_DS41)

nano: $(NANO)

glimmer: $(GLIMMER)

$(HSACO_GLIM): src/kernels/gfx1151/glimmer_kernels.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py src/kernels/gfx1151/glimmer_kernels.ll $@ $(BUILD)/glimmer_kernels.s

$(HSACO_GLIM_ZST): $(HSACO_GLIM)
	zstd -22 --ultra -q -f $< -o $@

$(GLIMMER): $(HSACO_GLIM_ZST) src/glimmer/glimmer_assets.c src/glimmer/glimmer_engine.c src/glimmer/glimmer_server.c src/glimmer/glimmer_main.c src/glimmer/glimmer_engine.h src/braid/braid_tp.c src/braid/braid_tp.h src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c src/server/jko_auth.h src/jaikooo.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS_SIZE) src/glimmer/glimmer_assets.c src/glimmer/glimmer_engine.c src/glimmer/glimmer_server.c src/glimmer/glimmer_main.c src/braid/braid_tp.c src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c -o $@ $(LDFLAGS)
	@ls -lh $@

$(HSACO_NANO): src/kernels/gfx1151/nano_kernels.ll src/kernels/gfx1151/nano_turbo.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py src/kernels/gfx1151/nano_kernels.ll,src/kernels/gfx1151/nano_turbo.ll $@ $(BUILD)/nano_kernels.s

$(HSACO_NANO_ZST): $(HSACO_NANO)
	zstd -22 --ultra -q -f $< -o $@

$(NANO): $(HSACO_NANO_ZST) src/nano/nano_assets.c src/nano/nano_engine.c src/nano/nano_server.c src/nano/nano_main.c src/nano/nano_engine.h src/braid/braid_tp.c src/braid/braid_tp.h src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c src/server/jko_auth.h src/jaikooo.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS_SIZE) -DJKO_NANO_TOK src/nano/nano_assets.c src/nano/nano_engine.c src/nano/nano_server.c src/nano/nano_main.c src/braid/braid_tp.c src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c -o $@ $(LDFLAGS)
	@ls -lh $@

$(HSACO_DS41): src/kernels/gfx1151/ds41_kernels.ll src/kernels/gfx1151/ds41_phase2.ll src/kernels/gfx1151/ds41_wave4.ll src/kernels/gfx1151/ds41_wave5.ll src/kernels/gfx1151/ds41_wave6.ll src/kernels/gfx1151/ds41_wave7.ll src/kernels/gfx1151/ds41_wave8.ll src/kernels/gfx1151/ds41_wave8c.ll src/kernels/gfx1151/ds41_wave9.ll src/kernels/gfx1151/ds41_wave10.ll src/kernels/gfx1151/ds41_wave11.ll src/kernels/gfx1151/ds41_wave12.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py src/kernels/gfx1151/ds41_kernels.ll,src/kernels/gfx1151/ds41_phase2.ll,src/kernels/gfx1151/ds41_wave4.ll,src/kernels/gfx1151/ds41_wave5.ll,src/kernels/gfx1151/ds41_wave6.ll,src/kernels/gfx1151/ds41_wave7.ll,src/kernels/gfx1151/ds41_wave8.ll,src/kernels/gfx1151/ds41_wave8c.ll,src/kernels/gfx1151/ds41_wave9.ll,src/kernels/gfx1151/ds41_wave10.ll,src/kernels/gfx1151/ds41_wave11.ll,src/kernels/gfx1151/ds41_wave12.ll $@ $(BUILD)/ds41_kernels.s

$(BRAID): src/braid/braid_uring.c src/braid/braid_pool.c src/braid/braid_tp.c src/braid/ds41_engine.c src/braid/braid_server.c src/braid/braid_bench.c src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c src/braid/braid_format.h src/braid/braid_uring.h src/braid/braid_pool.h src/braid/braid_tp.h src/braid/braid_mem.h src/braid/ds41_engine.h src/braid/ds41_quants.h src/server/jko_auth.h src/jaikooo.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS_HOT) -DJKO_BRAID_TOK src/braid/braid_uring.c src/braid/braid_pool.c src/braid/braid_tp.c src/braid/ds41_engine.c src/braid/braid_server.c src/braid/braid_bench.c src/hal/hsa_kfd.c src/hal/sys_tune.c src/core/gguf.c src/core/tokenizer.c -o $@ $(LDFLAGS)
	@ls -lh $@

$(HSACO0): src/kernels/gfx1151/phase0_kernels.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py $< $@ $(BUILD)/phase0_kernels.s

$(HSACO1): src/kernels/gfx1151/qwen4_gemv.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py $< $@ $(BUILD)/qwen4_gemv.s

$(HSACO2): src/kernels/gfx1151/qwen4_ops.ll src/kernels/gfx1151/inkling2_ops.ll tools/gfx1151_build.py
	@mkdir -p $(BUILD)
	python3 tools/gfx1151_build.py src/kernels/gfx1151/qwen4_ops.ll,src/kernels/gfx1151/inkling2_ops.ll $@ $(BUILD)/qwen4_ops.s

$(ASSETS): $(HSACO0) $(HSACO1) $(HSACO2) src/ui/web/index.html tools/pack_assets.py
	python3 tools/pack_assets.py $(HSACO0) $(HSACO1) $(HSACO2) src/ui/web/index.html $@

$(ASSETS_LIB): $(HSACO0) $(HSACO1) $(HSACO2) tools/pack_assets.py
	python3 tools/pack_assets.py $(HSACO0) $(HSACO1) $(HSACO2) /dev/null $@

$(OBJ)/core/jko_assets.o: src/core/jko_assets.c src/jaikooo.h $(ASSETS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_SIZE) -c $< -o $@

$(OBJ)/core/jko_assets_lib.o: src/core/jko_assets.c src/jaikooo.h $(ASSETS_LIB)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_SIZE) -DJKO_LIB_ASSETS -c $< -o $@

$(HOT_OBJS): $(OBJ)/%.o: src/%.c src/jaikooo.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_HOT) -c $< -o $@

$(filter-out $(OBJ)/core/jko_assets.o,$(CORE_SIZE_OBJS) $(CLI_SIZE_OBJS)): $(OBJ)/%.o: src/%.c src/jaikooo.h src/server/jko_auth.h src/core/jko_req_scope.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_SIZE) -c $< -o $@

$(LIB_API_OBJS): $(OBJ)/%.o: src/%.c src/jaikooo.h include/jaikooo.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_SIZE) -c $< -o $@

$(TARGET): $(CLI_OBJS)
	$(CC) $(CLI_OBJS) -o $@ $(LDFLAGS)
	@ls -lh $@

$(SHLIB): $(LIB_OBJS)
	$(CC) -shared $(LIB_OBJS) -o $@ $(LDFLAGS) -Wl,-soname,libjaikooo.so.1
	@ls -lh $@

$(STLIB): $(LIB_OBJS)
	$(AR) rcs $@ $(LIB_OBJS)
	@ls -lh $@

$(PKGCFG): Makefile FORCE
	@mkdir -p $(BUILD)
	@printf 'prefix=%s\nexec_prefix=$${prefix}\nlibdir=$${exec_prefix}/lib\nincludedir=$${prefix}/include\n\nName: jaikooo\nDescription: Bare-metal Linux LLM engine for AMD Strix Halo (Ninmu Labs)\nVersion: 2.17.0\nLibs: -L$${libdir} -ljaikooo\nCflags: -I$${includedir}\n' "$(PREFIX)" > $@

OMARCHY_DIR := packaging/omarchy
STAGE := $(DESTDIR)$(PREFIX)
UNITDIR ?= $(if $(filter /usr,$(PREFIX)),lib,share)/systemd/user

install: all lib braid nano glimmer
	install -Dm755 -t "$(STAGE)/bin" $(TARGET) $(BRAID) $(NANO) $(GLIMMER) tools/jaikooo-hub tools/jaikooo-braid-pack
	install -Dm644 -t "$(STAGE)/share/jaikooo" $(HSACO_DS41) $(HSACO0)
	install -Dm755 $(SHLIB) "$(STAGE)/lib/libjaikooo.so.1"
	ln -sf libjaikooo.so.1 "$(STAGE)/lib/libjaikooo.so"
	install -Dm644 $(STLIB) "$(STAGE)/lib/libjaikooo.a"
	install -Dm644 include/jaikooo.h "$(STAGE)/include/jaikooo.h"
	install -Dm644 $(PKGCFG) "$(STAGE)/lib/pkgconfig/jaikooo.pc"
	install -Dm755 $(OMARCHY_DIR)/jaikooo-serve "$(STAGE)/lib/jaikooo/jaikooo-serve"
	sed 's|=/usr/lib/jaikooo/jaikooo-serve|="$(PREFIX)/lib/jaikooo/jaikooo-serve"|' $(OMARCHY_DIR)/jaikooo.service > $(BUILD)/jaikooo.service
	install -Dm644 $(BUILD)/jaikooo.service "$(STAGE)/$(UNITDIR)/jaikooo.service"
	install -Dm644 LICENSE "$(STAGE)/share/licenses/jaikooo/LICENSE"

# Optional desktop package. No Qt configuration or linkage in the engine build.
omarchy:
	$(OMARCHY_DIR)/chat/bin/build

verify-omarchy:
	$(OMARCHY_DIR)/chat/bin/test
	$(OMARCHY_DIR)/test-integration

install-omarchy: omarchy
	cmake --install $(OMARCHY_DIR)/chat/build --prefix "$(PREFIX)"
	install -Dm755 -t "$(STAGE)/bin" $(addprefix $(OMARCHY_DIR)/,jaikooo-setup jaikooo-tune-strix-halo jaikooo-models jaikooo-sanity jaikooo-startup)
	install -Dm644 -t "$(STAGE)/share/jaikooo" $(OMARCHY_DIR)/hypr-jaikooo.*
	install -Dm644 $(OMARCHY_DIR)/skill/SKILL.md "$(STAGE)/share/jaikooo/skill/SKILL.md"
	install -Dm644 -t "$(STAGE)/share/jaikooo/omarchy-plugin" $(OMARCHY_DIR)/plugin/manifest.json $(OMARCHY_DIR)/plugin/BarWidget.qml $(OMARCHY_DIR)/plugin/icon.png
	install -Dm644 -t "$(STAGE)/share/jaikooo/omarchy-plugin/i18n" $(OMARCHY_DIR)/plugin/i18n/*.json

verify: $(TARGET) $(SHLIB)
	python3 tests/formal/verify_invariants.py
	@if command -v uv >/dev/null 2>&1; then uv run --quiet --with z3-solver python3 tests/formal/verify_z3.py; \
	elif python3 -c "import z3" 2>/dev/null; then python3 tests/formal/verify_z3.py; \
	else echo "[SKIP] Z3 not installed (install z3/uv to run SMT proofs)"; fi
	$(CC) -std=c23 -D_GNU_SOURCE -O2 -fsanitize=address,undefined -Wall -Wextra \
		tests/formal/verify_cbatch_bfs.c -o $(BUILD)/verify_cbatch_bfs
	./$(BUILD)/verify_cbatch_bfs
	$(CC) -std=c23 -D_GNU_SOURCE -O2 -fsanitize=address,undefined -Wall -Wextra -Isrc \
		tests/formal/verify_braid_mem.c -o $(BUILD)/verify_braid_mem
	./$(BUILD)/verify_braid_mem
	$(CC) -std=c23 -D_GNU_SOURCE -march=znver5 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Isrc -I/opt/rocm/include \
		tests/formal/fuzz_parsers.c $(HOT_SRCS) $(CORE_SIZE_SRCS) $(LIB_API_SRCS) \
		-o $(BUILD)/fuzz_parsers -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhsa-runtime64 -lzstd -lm -pthread
	./$(BUILD)/fuzz_parsers
	$(CC) -std=c23 -D_GNU_SOURCE -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Isrc \
		tests/formal/verify_security_http.c src/server/http_server.c src/glimmer/glimmer_server.c src/nano/nano_server.c src/core/tokenizer.c src/core/gguf.c \
		-o $(BUILD)/verify_security_http -pthread
	./$(BUILD)/verify_security_http
	$(CC) -std=c23 -D_GNU_SOURCE -O2 -Wall -Wextra -Isrc -I/opt/rocm/include \
		tests/formal/verify_gpu_oracle.c src/hal/sys_tune.c src/hal/hsa_kfd.c src/core/jko_assets.c \
		-o $(BUILD)/verify_gpu_oracle -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lhsa-runtime64 -lzstd -lm -pthread
	./$(BUILD)/verify_gpu_oracle
	@rm -f $(BUILD)/verify_cbatch_bfs $(BUILD)/verify_braid_mem $(BUILD)/fuzz_parsers $(BUILD)/verify_security_http $(BUILD)/verify_gpu_oracle

test: $(TARGET)
	./$(TARGET) probe
	./$(TARGET) bench-kernels ~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-I4R128.gguf

clean:
	rm -rf $(BUILD) $(OMARCHY_DIR)/chat/build
