cargo run --release --no-default-features --bin sb_diagnose -- \
  --n 32 --ns 4 --dt 0.05 --n-iter 10000 --seeds 200 --n-instances 5 \
  --c2 0.01,0.05,0.25,1,5,25 --c3 0.01,0.05,0.25,1,5,25 