### In The Wild with 28 Active Installs
> [FFAI](https://github.com/Remade-With-Rust/FFAI) runs ternary language models on `rusty_ternary`: its
> Minerva engine (`ffai-minerva`) reads BitNet b1.58 GGUF files through this crate's reader and packing, and
> checks its SIMD kernels against this crate's integer kernels. That is how it runs on x86, ARM and in the
> browser with no GPU, no Python and no C.

# rusty_ternary

The format of ternary ([BitNet b1.58](https://arxiv.org/abs/2402.17764)) model weights, in Rust
with no dependencies and no `unsafe`:

- `quant`: the weight quantiser (absmean, to −1 / 0 / +1 with one scale a tensor) and the
  per-token 8-bit activation quantiser;
- `i2s`: `I2_S`, the 2-bit packing that bitnet.cpp's GGUF files hold weights in;
- `gguf`: a strict GGUF reader (eager or lazy) with the tensor types a ternary model holds;
- `kernel`: the integer products (2-bit weights × 8-bit activations), scalar. They are the
  definition: a faster kernel (SIMD, GPU) is checked against them with `assert_eq!`, which
  integer arithmetic allows.

Unpacking and repacking Microsoft's published `bitnet-b1.58-2B-4T-gguf` reproduces its bytes.
Where the reference implementations disagree with each other, the crate documentation says
which side this crate takes and why.

```rust
use rusty_ternary::{i2s, kernel, quant};

let (rows, cols) = (2, 128);
let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
let t = quant::ternarize(&w);
let packed = i2s::pack(&t.trits, rows, cols, t.scale)?;

let x: Vec<f32> = (0..cols).map(|i| (i as f32).sin()).collect();
let mut a = vec![0i8; cols];
let act_scale = quant::act_quant(&x, &mut a);

let mut sums = vec![0i32; rows];
kernel::gemv(&packed, rows, cols, &a, &mut sums)?;
let y: Vec<f32> = sums.iter().map(|&s| kernel::finish(s, act_scale, t.scale)).collect();
# Ok::<(), rusty_ternary::Error>(())
```

Minimum Rust: 1.95.

## License

MIT or Apache-2.0, at your option.
