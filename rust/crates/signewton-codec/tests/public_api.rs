// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Integration tests exercising the ergonomic crate-root Rust API of `signewton_codec`.

use std::time::Duration;

use signewton_codec::{
    concat, contiguous_ranges, decode_group, encode_blocks, encode_group, encode_tagged,
    slice_blocks, split_tagged, time_block_sizes, update, upsert, BlockSizing, DiffOrders, Effort,
    EncodeOptions, Grids, Params, SeriesInput, SeriesOrder, SplitOptions, TaggedOptions,
    TimeBlockSizing, TimeUnit, UpdateOptions, UpsertOptions, MAX_EFFORT, MIN_EFFORT,
};

fn sine_samples(n: usize, freq: f64) -> Vec<f64> {
    (0..n)
        .map(|i| 100.0 + 25.0 * (i as f64 * freq).sin())
        .collect()
}

#[test]
fn untimed_encode_decode_and_efforts() {
    let mut samples = sine_samples(2500, 0.03);
    samples[10] = f64::NAN;
    samples[20] = f64::INFINITY;
    samples[30] = f64::NEG_INFINITY;

    let mut reference: Option<Vec<f64>> = None;
    for level in MIN_EFFORT..=MAX_EFFORT {
        let effort = Effort::new(level).unwrap();
        let opts = EncodeOptions::default().with_effort(effort);
        let enc = encode_group(&samples, 1000, &opts).unwrap();
        assert_eq!(enc.block_min.len(), 3);
        assert!(enc.block_start_times.is_none());
        assert!(enc.tags.is_none());

        let dec = decode_group(&enc.payload).unwrap();
        assert_eq!(dec.values.len(), samples.len());
        assert_eq!(dec.block_sizes, vec![1000, 1000, 500]);
        assert!(dec.times.is_none());
        assert_eq!(dec.time_unit(), None);
        assert!(!dec.is_tagged());
        assert!(dec.series().is_err());
        assert!(dec.series_by_tag("a").is_none());

        assert!(dec.values[10].is_nan());
        assert_eq!(dec.values[20], f64::INFINITY);
        assert_eq!(dec.values[30], f64::NEG_INFINITY);

        if let Some(ref expected) = reference {
            for (a, b) in dec.values.iter().zip(expected.iter()) {
                if a.is_nan() {
                    assert!(b.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        } else {
            reference = Some(dec.values);
        }
    }
}

#[test]
fn timed_encode_blocks_with_tolerance_and_tag() {
    let samples = sine_samples(600, 0.05);
    let base: i64 = 1_700_000_000_000;
    let ticks: Vec<i64> = (0..600).map(|i| base + i * 100).collect();

    let params = Params::default()
        .with_quantize_bits(6, 14)
        .with_diff_orders(DiffOrders::ORDER_0 | DiffOrders::ORDER_1)
        .with_grids(Grids::Decimal)
        .with_noise_floor_sigma(0.0);

    let opts = EncodeOptions::default()
        .with_params(params)
        .with_times(&ticks, TimeUnit::Millis)
        .with_tag("temp.c")
        .with_tolerance(0.05);

    let enc = encode_blocks(&samples, &[250, 0, 350], &opts).unwrap();
    assert_eq!(enc.tags.as_deref(), Some(&["temp.c".to_string()][..]));
    assert_eq!(enc.series_block_counts.as_deref(), Some(&[3usize][..]));

    let dec = decode_group(&enc.payload).unwrap();
    assert_eq!(dec.time_unit(), Some(TimeUnit::Millis));
    assert_eq!(dec.times.as_deref(), Some(ticks.as_slice()));
    assert_eq!(dec.block_sizes, vec![250, 0, 350]);
    for (&orig, &rec) in samples.iter().zip(dec.values.iter()) {
        assert!((orig - rec).abs() <= 0.05 + 1e-12);
    }

    let view = dec.series_by_tag("temp.c").expect("tag present");
    assert_eq!(view.tag, "temp.c");
    assert_eq!(view.values, dec.values.as_slice());
    assert_eq!(view.times, Some(ticks.as_slice()));
    assert_eq!(view.block_sizes, &[250, 0, 350]);
}

#[test]
fn tagged_multi_series_split_and_concat() {
    let base: i64 = 1_700_000_000_000;
    let n = 1200;
    let ticks_a: Vec<i64> = (0..n).map(|i| base + (i as i64) * 100).collect();
    let ticks_b: Vec<i64> = (0..n).map(|i| base + (i as i64) * 200).collect();
    let vals_a = sine_samples(n, 0.02);
    let vals_b: Vec<f64> = (0..n).map(|i| (i % 10) as f64 * 0.5).collect();

    let series = [
        (
            "sensor.a",
            SeriesInput::new(&vals_a, &ticks_a).with_tolerance(0.01),
        ),
        (
            "sensor.b",
            SeriesInput::new(&vals_b, &ticks_b).with_block_sizes(&[600, 600]),
        ),
    ];

    let opts = TaggedOptions::default()
        .with_block_sizing(BlockSizing::Time(
            TimeBlockSizing::default().with_preferred_size(300),
        ))
        .with_order(SeriesOrder::Tag)
        .with_effort(Effort::new(3).unwrap());

    let enc = encode_tagged(&series, TimeUnit::Millis, &opts).unwrap();
    assert_eq!(
        enc.tags.as_deref(),
        Some(&["sensor.a".to_string(), "sensor.b".to_string()][..])
    );

    let dec = decode_group(&enc.payload).unwrap();
    assert!(dec.is_tagged());
    let views = dec.series().unwrap();
    assert_eq!(views.len(), 2);
    assert_eq!(views[0].tag, "sensor.a");
    assert_eq!(views[1].tag, "sensor.b");
    assert_eq!(views[1].block_sizes, &[600, 600]);
    assert_eq!(views[0].times, Some(ticks_a.as_slice()));
    assert_eq!(views[1].times, Some(ticks_b.as_slice()));

    // Verify split_tagged preserves decoded values bit-for-bit.
    let split = split_tagged(&enc.payload, None, &SplitOptions::default()).unwrap();
    assert_eq!(split.len(), 2);
    assert_eq!(split[0].0, "sensor.a");
    assert_eq!(split[1].0, "sensor.b");
    let dec_a = decode_group(&split[0].1).unwrap();
    assert_eq!(dec_a.tags(), Some(&["sensor.a".to_string()][..]));
    assert_eq!(dec_a.values, views[0].values);

    // Split subset with keep_tag = false.
    let split_b = split_tagged(
        &enc.payload,
        Some(&["sensor.b"]),
        &SplitOptions::default().with_keep_tag(false),
    )
    .unwrap();
    assert_eq!(split_b.len(), 1);
    let dec_b = decode_group(&split_b[0].1).unwrap();
    assert!(!dec_b.is_tagged());
    assert_eq!(dec_b.values, views[1].values);

    // Slice blocks and concat back losslessly.
    let left = slice_blocks(&split[1].1, 0, 1, Effort::DEFAULT).unwrap();
    let right = slice_blocks(&split[1].1, 1, 2, Effort::DEFAULT).unwrap();
    let rejoined = concat(&[&left, &right], Effort::DEFAULT).unwrap();
    let dec_rejoined = decode_group(&rejoined).unwrap();
    assert_eq!(dec_rejoined.values, views[1].values);
    assert_eq!(dec_rejoined.times, Some(ticks_b));
}

#[test]
fn time_block_sizes_and_contiguous_ranges_semantics() {
    let base: i64 = 1_700_000_000_000;
    // 10 Hz for 30 seconds = 300 samples
    let ticks: Vec<i64> = (0..300).map(|i| base + i * 100).collect();
    let sizing = TimeBlockSizing::default().with_preferred_size(50);
    let sizes = time_block_sizes(&ticks, TimeUnit::Millis, &sizing).unwrap();
    assert_eq!(sizes.iter().sum::<usize>(), 300);
    // 5s buckets at 10 Hz hold 50 samples each -> 6 blocks of 50.
    assert_eq!(sizes, vec![50, 50, 50, 50, 50, 50]);

    // Pre-1970 negative timestamps work cleanly.
    let pre: Vec<i64> = (-120..0).collect();
    let pre_sizes = time_block_sizes(&pre, TimeUnit::Seconds, &TimeBlockSizing::default()).unwrap();
    assert_eq!(pre_sizes.iter().sum::<usize>(), 120);

    // Contiguous ranges with a gap.
    let mut gapped: Vec<i64> = (0..10).map(|i| base + i * 1000).collect();
    gapped.extend((20..30).map(|i| base + i * 1000));
    let ranges = contiguous_ranges(&gapped, None, None).unwrap();
    assert_eq!(ranges.len(), 2);
    assert_eq!(ranges[0], (base - 500, base + 9 * 1000 + 501));
    assert_eq!(ranges[1], (base + 20 * 1000 - 500, base + 29 * 1000 + 501));

    // Wide i64 span > i64::MAX does not overflow.
    let wide = [
        -(5_000_000_000_000_000_000i64),
        5_000_000_000_000_000_000i64,
    ];
    let r_wide = contiguous_ranges(&wide, Some(1000), Some(0)).unwrap();
    assert_eq!(r_wide.len(), 2);

    // Empty and single-sample edge cases.
    assert!(time_block_sizes(&[], TimeUnit::Millis, &sizing)
        .unwrap()
        .is_empty());
    assert!(contiguous_ranges(&[], None, None).unwrap().is_empty());
    assert_eq!(
        contiguous_ranges(&[base], None, None).unwrap(),
        vec![(base, base + 1)]
    );
}

#[test]
fn update_and_upsert_preserve_untouched_blocks() {
    let base: i64 = 1_700_000_000_000;
    let samples = sine_samples(300, 0.05);
    let ticks: Vec<i64> = (0..300).map(|i| base + i * 1000).collect();

    let enc = encode_group(
        &samples,
        100,
        &EncodeOptions::default().with_times(&ticks, TimeUnit::Millis),
    )
    .unwrap();
    let orig_dec = decode_group(&enc.payload).unwrap();

    // Update block 1 and append block 4 (leaving block 3 empty), passed out of order.
    let new_b1 = vec![42.0; 50];
    let new_t1: Vec<i64> = (0..50).map(|i| base + (100 + i) * 1000).collect();
    let new_b4 = vec![99.0; 10];
    let new_t4: Vec<i64> = (0..10).map(|i| base + (400 + i) * 1000).collect();

    let upd = update(
        &enc.payload,
        &[(4, &new_b4, Some(&new_t4)), (1, &new_b1, Some(&new_t1))],
        &UpdateOptions::default(),
    )
    .unwrap();
    assert_eq!(upd.indices, vec![1, 3, 4]);

    let dec_upd = decode_group(&upd.payload).unwrap();
    assert_eq!(dec_upd.block_sizes, vec![100, 50, 100, 0, 10]);
    // Untouched block 0 is bit-for-bit identical.
    assert_eq!(&dec_upd.values[..100], &orig_dec.values[..100]);

    // Upsert with contiguous_ranges delete_ranges replacing a jittered window in block 1.
    let backfill_t: Vec<i64> = (0..20).map(|i| base + (105 + i) * 1000 + 250).collect();
    let backfill_v = vec![77.5; 20];
    let del_ranges = contiguous_ranges(&backfill_t, None, None).unwrap();
    let ups = upsert(
        &enc.payload,
        &backfill_v,
        &backfill_t,
        &UpsertOptions::default()
            .with_delete_ranges(&del_ranges)
            .with_block_sizing(BlockSizing::Fixed(100)),
    )
    .unwrap();
    let dec_ups = decode_group(&ups.payload).unwrap();
    // Block 0 and Block 2 were untouched and carried over bit-for-bit!
    assert_eq!(&dec_ups.values[..100], &orig_dec.values[..100]);
    let tail_start = dec_ups.values.len() - 100;
    assert_eq!(&dec_ups.values[tail_start..], &orig_dec.values[200..300]);
}

#[test]
fn validation_errors() {
    assert!(Effort::new(0).is_err());
    assert!(Effort::new(10).is_err());
    assert!(DiffOrders::from_mask(0).is_err());
    assert!(DiffOrders::from_mask(0x10).is_err());
    assert!(DiffOrders::from_orders(&[]).is_err());
    assert!(DiffOrders::from_orders(&[4]).is_err());

    assert!(Params::default()
        .with_quantize_bits(0, 16)
        .validate()
        .is_err());
    assert!(Params::default()
        .with_quantize_bits(12, 8)
        .validate()
        .is_err());
    assert!(Params::default()
        .with_noise_floor_sigma(-0.1)
        .validate()
        .is_err());
    assert!(Params::default()
        .with_noise_floor_sigma(f64::NAN)
        .validate()
        .is_err());
    assert!(Params::default()
        .with_target_bits_per_sample(Some(5.9))
        .validate()
        .is_err());
    assert!(Params::default().with_time_error(0.6).validate().is_err());
    assert!(Params::default().with_time_error(-0.01).validate().is_err());

    assert!(TimeUnit::from_code(0).is_err());
    assert!(TimeUnit::from_code(5).is_err());
    assert!(TimeUnit::Seconds
        .duration_to_ticks(Duration::from_millis(500))
        .is_err());
    assert_eq!(
        TimeUnit::Millis
            .duration_to_ticks(Duration::from_secs(5))
            .unwrap(),
        5_000
    );

    // Extreme cadence near 2^63 must saturate max_gap rather than wrap u64.
    let extreme = [i64::MIN + 10, 0, i64::MAX - 10];
    let ranges = contiguous_ranges(&extreme, None, None).unwrap();
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0], (i64::MIN + 1, i64::MAX));

    assert!(encode_group(&[], 10, &EncodeOptions::default()).is_err());
    assert!(encode_group(&[1.0], 0, &EncodeOptions::default()).is_err());
    assert!(encode_group(&[1.0], 1, &EncodeOptions::default().with_tolerance(-1.0)).is_err());
    assert!(contiguous_ranges(&[i64::MAX], None, None).is_err());
    assert!(contiguous_ranges(&[10, 5], None, None).is_err());
    assert!(contiguous_ranges(&[10], Some(0), None).is_err());
    assert!(contiguous_ranges(&[10], None, Some(-1)).is_err());
}
