{
  description = "Flake for the core-eval shared-prefix attention kernel (SM90a launcher over pinned FA3)";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels/torch-2.15.0-final";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
