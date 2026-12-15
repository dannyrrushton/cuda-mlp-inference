NVCC      ?= nvcc
ARCH      ?= native
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo

mlp_inference: mlp_inference.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -o $@ $<

run: mlp_inference
	./mlp_inference

profile: mlp_inference
	ncu --set full -o mlp_profile ./mlp_inference

clean:
	rm -f mlp_inference *.ncu-rep

.PHONY: run profile clean
