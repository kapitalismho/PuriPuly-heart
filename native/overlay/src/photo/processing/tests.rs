use super::*;
use image::Rgb;
use std::path::PathBuf;

fn photo(width: u32, height: u32) -> WorkingPhoto {
    WorkingPhoto::new(Arc::new(RgbImage::new(width, height)), [width, height]).unwrap()
}

#[test]
fn decoded_source_is_shared_and_custom_aspects_use_actual_content_height() {
    let original = Arc::new(RgbImage::new(1920, 1080));
    let work = WorkingPhoto::new(original.clone(), DEFAULT_MAX_DIMENSIONS).unwrap();
    assert!(Arc::ptr_eq(&original, &work.pixels));
    assert_eq!(work.reference_scale, 0.75);
    let wide =
        WorkingPhoto::new(Arc::new(RgbImage::new(3840, 1080)), DEFAULT_MAX_DIMENSIONS).unwrap();
    assert_eq!(wide.pixels.dimensions(), (1920, 540));
    assert_eq!(wide.reference_scale, 0.375);
    assert_eq!(
        wide.map_bbox([100.5, 20.5, 200.5, 50.5]),
        Rect {
            left: 50.25,
            top: 10.25,
            right: 100.25,
            bottom: 25.25
        }
    );
}

#[test]
fn supported_resolutions_scale_absolute_constants_once_not_derived_geometry() {
    for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
        let work = photo(width, height);
        let s = height as f32 / 1440.0;
        let bbox = Rect {
            left: 100.0 * s,
            top: 100.0 * s,
            right: 500.0 * s,
            bottom: 220.0 * s,
        };
        let (_, roi, glyph) = geometry(&work, bbox, 3).unwrap();
        assert_eq!(glyph, 40.0 * s);
        let expected = (0.8 * glyph)
            .round_ties_even()
            .clamp(6.0 * s, 80.0 * s)
            .round_ties_even()
            .max(1.0);
        assert_eq!(roi.x, (bbox.left - expected).floor() as u32);
        let tiny = Rect {
            bottom: bbox.top + 1.0,
            ..bbox
        };
        assert_eq!(geometry(&work, tiny, 3).unwrap().2, 8.0 * s);
    }
    let work =
        WorkingPhoto::new(Arc::new(RgbImage::new(3840, 2160)), DEFAULT_MAX_DIMENSIONS).unwrap();
    assert_eq!(work.reference_scale, 0.75);
    assert_eq!(
        geometry(&work, work.map_bbox([200.0, 200.0, 1000.0, 440.0]), 3)
            .unwrap()
            .2,
        40.0
    );
}

#[test]
fn source_geometry_requires_complete_physical_line_count_and_vertical_extent() {
    let work = photo(2560, 1440);
    let bbox = Rect {
        left: 10.25,
        top: 20.5,
        right: 50.25,
        bottom: 220.5,
    };
    assert_eq!(
        geometry(&work, bbox, 0).unwrap_err(),
        "photo_source_lines_required"
    );
    assert_eq!(geometry(&work, bbox, 2).unwrap().2, 20.0);
    assert!(candidate_region(&work, bbox).unwrap().height >= 200);
    assert!(geometry(
        &work,
        Rect {
            left: f32::NAN,
            ..bbox
        },
        1
    )
    .is_err());
    assert!(geometry(
        &work,
        Rect {
            right: -1.0,
            ..bbox
        },
        1
    )
    .is_err());
}

#[test]
fn keep_rule_matches_nfkc_unicode_alphanumeric_lowercase() {
    assert!(keep_original(" ＡＢＣ＿１２３！\n", "abc123"));
    assert!(keep_original("Straße — Ⅳ", "straße IV"));
    assert!(keep_original("ガ", "ガ"));
    assert!(keep_original("Ος", "ΟΣ"));
    assert!(keep_original("عَلَم", "علم"));
    assert!(keep_original("\u{0345}", ""));
    assert!(!keep_original("Tea 5", "Tea 6"));
    assert!(!keep_original("한글", "中文"));
}

#[test]
fn long_side_tiles_cover_the_edge_and_keep_dimensionless_overlap() {
    assert_eq!(tiles(100, 50), vec![(0, 100)]);
    assert_eq!(tiles(251, 50), vec![(0, 100), (85, 185), (151, 251)]);
    assert_eq!(tiles(5, 1), vec![(0, 2), (1, 3), (2, 4), (3, 5)]);
}

#[test]
fn mask_input_resize_preserves_planar_bytes_for_offset_and_clamped_tiles() {
    let source = RgbImage::from_fn(301, 139, |x, y| {
        Rgb([
            (x * 17 + y * 29) as u8,
            (x * 11 + y * 7 + 53) as u8,
            (x * 3 + y * 19 + x * y) as u8,
        ])
    });
    let mut actual = vec![0; MODEL_SIZE * MODEL_SIZE * 3];
    for ([x, y, width, height], expected) in [
        ([2, 7, 1, 1], 0x12e2_d47e_d73c_2325),
        ([3, 5, 19, 7], 0x42a5_770b_0dfe_3c42),
        ([11, 1, 13, 27], 0x07b7_9262_4219_b9aa),
        ([4, 4, 293, 131], 0xde37_fe74_a7f2_05b5),
    ] {
        resize_tile(&source, PixelRect { x, y, width, height }, &mut actual);
        let fnv1a = actual.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        assert_eq!(fnv1a, expected, "tile ({x}, {y}, {width}, {height})");
    }
}

#[test]
fn overlapping_tile_masks_threshold_after_interpolation_and_clip_fractional_boxes() {
    let roi = PixelRect {
        x: 10,
        y: 20,
        width: 6,
        height: 4,
    };
    let bbox = Rect {
        left: 10.75,
        top: 20.75,
        right: 15.25,
        bottom: 23.25,
    };
    let mut foreground = GrayImage::new(roi.width, roi.height);
    let values: Vec<f32> = (0..MODEL_SIZE * MODEL_SIZE)
        .map(|index| if index % MODEL_SIZE < MODEL_SIZE / 2 { 0.2 } else { 0.4 })
        .collect();
    let mut tile = PixelRect {
        x: roi.x,
        y: roi.y,
        width: 3,
        height: 4,
    };
    merge_tile_mask(&mut foreground, roi, tile, &values);
    tile.x += 2;
    merge_tile_mask(&mut foreground, roi, tile, &vec![0.3; MODEL_SIZE * MODEL_SIZE]);
    tile.x += 1;
    merge_tile_mask(&mut foreground, roi, tile, &vec![0.31; MODEL_SIZE * MODEL_SIZE]);
    let core = clipped_core(&foreground, roi, bbox);
    let expected = GrayImage::from_fn(roi.width, roi.height, |x, y| {
        Luma([if (2..=4).contains(&x) && (1..=2).contains(&y) { 255 } else { 0 }])
    });
    assert_eq!(core, expected);
}

#[test]
fn ellipse_dilation_and_sampling_ring_preserve_reference_shape() {
    let mut core = GrayImage::new(9, 9);
    core.put_pixel(4, 4, Luma([255]));
    assert_eq!(
        dilate(&core, 1, true)
            .as_raw()
            .iter()
            .filter(|&&p| p != 0)
            .count(),
        5
    );
    assert_eq!(
        dilate(&core, 3, false)
            .as_raw()
            .iter()
            .filter(|&&p| p != 0)
            .count(),
        49
    );
}

#[test]
fn dilation_matches_pixel_stamps_for_sparse_dense_and_clipped_masks() {
    for (width, height) in [(0, 0), (1, 13), (23, 1), (23, 13)] {
        for pattern in 0..4 {
            let core = GrayImage::from_fn(width, height, |x, y| {
                Luma([match pattern {
                    0 => 0,
                    1 if (x + y) % 3 == 0 => 1,
                    2 if x < width / 2 || y == height - 1 => 255,
                    3 => 255,
                    _ => 0,
                }])
            });
            for radius in [0i64, 1, 2, 5, 14] {
                for ellipse in [false, true] {
                    let mut expected = GrayImage::new(width, height);
                    for (x, y, pixel) in core.enumerate_pixels() {
                        if pixel[0] == 0 {
                            continue;
                        }
                        for dy in -radius..=radius {
                            let reach = if ellipse && radius != 0 {
                                (radius as f64
                                    * ((radius * radius - dy * dy) as f64 / (radius * radius) as f64)
                                        .sqrt())
                                .round_ties_even() as i64
                            } else {
                                radius
                            };
                            let py = i64::from(y) + dy;
                            for dx in -reach..=reach {
                                let px = i64::from(x) + dx;
                                if (0..i64::from(width)).contains(&px)
                                    && (0..i64::from(height)).contains(&py)
                                {
                                    expected.put_pixel(px as u32, py as u32, Luma([255]));
                                }
                            }
                        }
                    }
                    assert_eq!(dilate(&core, radius as u32, ellipse), expected);
                }
            }
        }
    }
}

#[test]
fn fill_uses_default_for_an_empty_core() {
    let work = photo(20, 15);
    let roi = PixelRect { x: 3, y: 4, width: 12, height: 8 };
    let core = GrayImage::new(roi.width, roi.height);
    assert_eq!(fill_color(&work, roi, &core, 12.0), [245, 245, 240]);
}

#[test]
fn fill_uses_the_border_when_the_core_leaves_no_sampling_ring() {
    let ink = [20, 30, 40];
    let pixels = RgbImage::from_fn(40, 30, |x, y| {
        Rgb(if (6..34).contains(&x) && (6..24).contains(&y) {
            ink
        } else {
            [240, 240, 240]
        })
    });
    let work = WorkingPhoto::new(Arc::new(pixels), [40, 30]).unwrap();
    let roi = PixelRect { x: 2, y: 2, width: 36, height: 26 };
    let core = GrayImage::from_pixel(roi.width, roi.height, Luma([255]));
    assert_eq!(fill_color(&work, roi, &core, 10.0), ink);
}

#[test]
fn fill_prefers_a_nearby_ring_to_the_distant_border() {
    let ink = [10, 20, 30];
    let text = |x, y| (35..45).contains(&x) && (35..65).contains(&y);
    let pixels = RgbImage::from_fn(100, 100, |x, y| {
        Rgb(if text(x, y) {
            if x < 41 { [220, 220, 220] } else { ink }
        } else if (32..48).contains(&x) && (32..68).contains(&y) {
            [240, 240, 240]
        } else {
            ink
        })
    });
    let work = WorkingPhoto::new(Arc::new(pixels), [100, 100]).unwrap();
    let roi = PixelRect { x: 0, y: 0, width: 100, height: 100 };
    let core = GrayImage::from_fn(roi.width, roi.height, |x, y| {
        Luma([if text(x, y) { 255 } else { 0 }])
    });
    assert_eq!(fill_color(&work, roi, &core, 30.0), ink);
}

#[test]
fn wider_ellipse_erase_extends_along_stroke_edges_without_filling_corners() {
    let core = GrayImage::from_fn(12, 12, |x, y| {
        Luma([if (3..6).contains(&x) && (4..8).contains(&y) { 255 } else { 0 }])
    });
    let narrow = dilate(&core, 1, true);
    let wide = dilate(&core, erase_radius(20.0, 0.75), true);
    for (x, y, before, after) in [
        (6, 5, 255, 255),
        (7, 5, 0, 255),
        (8, 5, 0, 0),
        (7, 3, 0, 255),
        (4, 2, 0, 255),
        (7, 2, 0, 0),
    ] {
        assert_eq!(narrow.get_pixel(x, y)[0], before);
        assert_eq!(wide.get_pixel(x, y)[0], after);
    }
}

#[test]
fn refreshed_erase_uses_actual_height_radius_and_preserves_prepared_measurements() {
    let mut workspace = telea::Workspace::default();
    for (height, extra) in [(719, 1), (1068, 1), (1080, 1), (1440, 1), (2160, 2)] {
        let work = WorkingPhoto::new(
            Arc::new(RgbImage::from_fn(height, height, |x, y| {
                Rgb([
                    (x * 17 % 251) as u8,
                    (y * 23 % 251) as u8,
                    (x * y % 251) as u8,
                ])
            })),
            [height, height],
        )
        .unwrap();
        let roi = PixelRect {
            x: 20,
            y: 20,
            width: 60,
            height: 60,
        };
        let core = GrayImage::from_fn(60, 60, |x, y| {
            Luma([if (20..40).contains(&x) && (20..40).contains(&y) {
                255
            } else {
                0
            }])
        });
        for (glyph, baseline) in [(20.0, 1), (50.0, 2), (70.0, 4)] {
            let mut region = PreparedRegion {
                bbox: Rect {
                    left: 40.0,
                    top: 40.0,
                    right: 60.0,
                    bottom: 60.0,
                },
                roi,
                recovered: core.clone(),
                core: core.clone(),
                glyph_size: glyph,
                source_lines: 1,
                fill: [7, 8, 9],
                erase: None,
                mask_ms: 17.0,
                erase_ms: 19.0,
            };
            let expected = erase_patch(
                &work,
                roi,
                &dilate(&core, baseline + extra, true),
                &work.pixels,
                &mut workspace,
            )
            .unwrap();
            let old =
                erase_patch(&work, roi, &dilate(&core, baseline, true), &work.pixels, &mut workspace).unwrap();
            assert_ne!(expected.pixels, old.pixels);
            refresh_erase(&work, &mut region, &work.pixels, &mut workspace).unwrap();
            let actual = region.erase.as_ref().unwrap();
            assert_eq!(actual.rect, roi);
            assert_eq!(actual.pixels, expected.pixels);
            assert_eq!(region.core, core);
            assert_eq!(region.fill, [7, 8, 9]);
            assert_eq!(region.glyph_size, glyph);
            assert_eq!(region.mask_ms, 17.0);
            assert!(region.erase_ms > 19.0);
        }
    }
}

#[test]
#[ignore = "requires selected external ONNX, ORT and controlled mask.json source fixture"]
fn selected_model_prepare_and_refresh_share_actual_scale_erase_support() {
    let root =
        PathBuf::from(std::env::var_os("PURI_PHOTO340_REFERENCE").expect("reference fixtures"));
    let model = PathBuf::from(std::env::var_os("PURI_PHOTO340_MODEL").expect("chosen ONNX model"));
    let runtime = PathBuf::from(std::env::var_os("PURI_PHOTO340_ORT").expect("ONNX Runtime"));
    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("mask.json")).unwrap()).unwrap();
    let original = Arc::new(
        image::open(fixture["source"].as_str().unwrap())
            .unwrap()
            .into_rgb8(),
    );
    let bbox: [f64; 4] = std::array::from_fn(|i| fixture["bbox"][i].as_f64().unwrap());
    let mut processor = MaskProcessor::new(&model, Some(&runtime)).unwrap();
    let mut workspace = telea::Workspace::default();
    for (height, extra) in [(719, 1), (1068, 1), (1080, 1), (1440, 1), (2160, 2)] {
        let width = (f64::from(original.width()) * f64::from(height) / f64::from(original.height()))
            .ceil() as u32;
        let work = WorkingPhoto::new(original.clone(), [width, height]).unwrap();
        assert_eq!(work.pixels.height(), height);
        let mut region = processor
            .prepare(
                &work,
                work.map_bbox(bbox),
                fixture["lines"].as_u64().unwrap() as u32,
                &work.pixels,
                &mut workspace,
            )
            .unwrap();
        let core = region.core.clone();
        assert!(core.pixels().filter(|p| p[0] != 0).count() > 100);
        let radius = (0.05 * region.glyph_size).round_ties_even().max(1.0) as u32 + extra;
        let expected = erase_patch(
            &work,
            region.roi,
            &dilate(&region.recovered, radius, true),
            &work.pixels,
            &mut workspace,
        )
        .unwrap();
        assert_eq!(region.erase.as_ref().unwrap().pixels, expected.pixels);
        let measurements = (
            region.fill,
            region.mask_ms,
            region.bbox,
            region.roi,
        );
        refresh_erase(&work, &mut region, &work.pixels, &mut workspace).unwrap();
        assert_eq!(region.erase.as_ref().unwrap().pixels, expected.pixels);
        assert_eq!(region.core, core);
        assert_eq!(
            (
                region.fill,
                region.mask_ms,
                region.bbox,
                region.roi
            ),
            measurements
        );
    }
}

#[test]
fn erase_patch_changes_only_masked_pixels_and_keeps_source_immutable() {
    let mut workspace = telea::Workspace::default();
    let original = Arc::new(RgbImage::from_fn(100, 100, |x, y| {
        if (40..60).contains(&x) && (40..60).contains(&y) {
            Rgb([0, 0, 0])
        } else {
            Rgb([200, 180, 160])
        }
    }));
    let work = WorkingPhoto {
        pixels: original.clone(),
        scale_x: 1.0,
        scale_y: 1.0,
        reference_scale: 1.0,
    };
    let roi = PixelRect {
        x: 30,
        y: 30,
        width: 40,
        height: 40,
    };
    let mask = GrayImage::from_fn(40, 40, |x, y| {
        Luma([if (10..30).contains(&x) && (10..30).contains(&y) {
            255
        } else {
            0
        }])
    });
    let patch = erase_patch(&work, roi, &mask, &original, &mut workspace).unwrap();
    let mut changed = 0;
    for (x, y, pixel) in patch.pixels.enumerate_pixels() {
        if mask.get_pixel(x, y)[0] == 0 {
            assert_eq!(pixel[3], 0);
        }
        if pixel[3] != 0 {
            changed += 1;
            assert_ne!(&pixel.0[..3], &original.get_pixel(x + 30, y + 30).0);
        }
    }
    assert_eq!(changed, 400);
    assert_eq!(original.get_pixel(50, 50).0, [0, 0, 0]);
}

#[test]
fn telea_rejects_mismatch_and_leaves_unmasked_image_unchanged() {
    let mut workspace = telea::Workspace::default();
    let image = RgbImage::from_fn(17, 15, |x, y| Rgb([x as u8 * 10, y as u8 * 10, 70]));
    assert_eq!(
        telea::inpaint(image.clone(), &GrayImage::new(17, 15), [0, 0], 5, &mut workspace).unwrap(),
        image
    );
    assert!(telea::inpaint(image, &GrayImage::new(16, 15), [2, 0], 5, &mut workspace).is_err());
}
#[test]
#[ignore = "requires controlled offline OpenCV reference fixtures via PURI_PHOTO340_REFERENCE"]
fn rust_telea_matches_controlled_opencv_reference() {
    let root = PathBuf::from(
        std::env::var_os("PURI_PHOTO340_REFERENCE").expect("reference fixture directory"),
    );
    let cases: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("telea.json")).unwrap()).unwrap();
    let mut workspace = telea::Workspace::default();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let source = image::open(root.join(format!("{name}_input.png")))
            .unwrap()
            .into_rgb8();
        let mask = image::open(root.join(format!("{name}_mask.png")))
            .unwrap()
            .into_luma8();
        let expected = image::open(root.join(format!("{name}_expected.png")))
            .unwrap()
            .into_rgb8();
        let start = std::time::Instant::now();
        let actual = telea::inpaint(
            source.clone(),
            &mask,
            [0, 0],
            case["radius"].as_u64().unwrap() as u32,
            &mut workspace,
        )
        .unwrap();
        let elapsed = start.elapsed();
        let differences = actual
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .filter(|(a, b)| a != b)
            .count();
        let max_difference = actual
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        eprintln!(
            "Telea {name}: {differences} channel differences, max={max_difference}, rust_ms={:.3}",
            elapsed.as_secs_f64() * 1000.0
        );
        assert_eq!(
            differences, 0,
            "OpenCV reference case {name}, maximum channel difference {max_difference}"
        );
        for (index, &value) in mask.as_raw().iter().enumerate() {
            if value == 0 {
                assert_eq!(
                    &actual.as_raw()[index * 3..index * 3 + 3],
                    &source.as_raw()[index * 3..index * 3 + 3]
                );
            }
        }
    }
}

#[test]
#[ignore = "requires controlled offline OpenCV byte resampling references"]
fn mask_preprocessing_matches_opencv_linear_bytes() {
    let root = PathBuf::from(
        std::env::var_os("PURI_PHOTO340_REFERENCE").expect("reference fixture directory"),
    );
    let cases: Vec<String> =
        serde_json::from_slice(&std::fs::read(root.join("resize.json")).unwrap()).unwrap();
    for name in cases {
        let input = image::open(root.join(format!("resize_{name}_input.png")))
            .unwrap()
            .into_rgb8();
        let expected = image::open(root.join(format!("resize_{name}_expected.png")))
            .unwrap()
            .into_rgb8();
        let mut actual = vec![0; MODEL_SIZE * MODEL_SIZE * 3];
        resize_tile(
            &input,
            PixelRect {
                x: 0,
                y: 0,
                width: input.width(),
                height: input.height(),
            },
            &mut actual,
        );
        let mut differences = 0;
        let mut maximum = 0;
        for (x, y, pixel) in expected.enumerate_pixels() {
            for channel in 0..3 {
                let value = actual
                    [channel * MODEL_SIZE * MODEL_SIZE + y as usize * MODEL_SIZE + x as usize];
                differences += usize::from(value != pixel[channel]);
                maximum = maximum.max(value.abs_diff(pixel[channel]));
            }
        }
        eprintln!("Mask input resize {name}: {differences} differing bytes, max={maximum}");
        assert_eq!(
            differences, 0,
            "OpenCV byte resize case {name}, max={maximum}"
        );
    }
}

#[test]
fn fill_uses_the_farthest_forty_percent_not_the_core_average() {
    let mut pixels = RgbImage::from_pixel(40, 30, Rgb([240, 240, 240]));
    let mut core = GrayImage::new(40, 30);
    for x in 10..20 {
        core.put_pixel(x, 15, Luma([255]));
        pixels.put_pixel(
            x,
            15,
            Rgb(if x < 16 {
                [220, 220, 220]
            } else {
                [100, 10, 30]
            }),
        );
    }
    let work = WorkingPhoto {
        pixels: Arc::new(pixels),
        scale_x: 1.0,
        scale_y: 1.0,
        reference_scale: 1.0,
    };
    let roi = PixelRect {
        x: 0,
        y: 0,
        width: 40,
        height: 30,
    };
    assert_eq!(fill_color(&work, roi, &core, 10.0), [100, 10, 30]);
}

#[test]
fn fill_sampling_preserves_even_color_medians_and_threshold_ties() {
    let roi = PixelRect { x: 0, y: 0, width: 40, height: 30 };
    let core = GrayImage::from_fn(roi.width, roi.height, |x, y| {
        Luma([if (10..20).contains(&x) && y == 15 { 255 } else { 0 }])
    });
    for (close_count, middle, far, expected) in [
        (6, [15, 25, 35], [10, 20, 30], [12, 22, 32]),
        (4, [80, 80, 80], [20, 20, 20], [80, 80, 80]),
    ] {
        let mut pixels = RgbImage::from_pixel(roi.width, roi.height, Rgb([240, 240, 240]));
        for x in 10..20 {
            pixels.put_pixel(
                x,
                15,
                Rgb(if x < 10 + close_count {
                    [220, 220, 220]
                } else if x < 18 {
                    middle
                } else {
                    far
                }),
            );
        }
        let work = WorkingPhoto::new(Arc::new(pixels), [roi.width, roi.height]).unwrap();
        assert_eq!(fill_color(&work, roi, &core, 10.0), expected);
    }
}

fn apply_erase(background: &mut RgbImage, patch: &ErasePatch) {
    for (x, y, pixel) in patch.pixels.enumerate_pixels() {
        if pixel[3] != 0 {
            background.put_pixel(
                patch.rect.x + x,
                patch.rect.y + y,
                Rgb([pixel[0], pixel[1], pixel[2]]),
            );
        }
    }
}

#[test]
fn erase_dependency_is_the_exact_scaled_expanded_input() {
    let work = photo(1920, 1080);
    let roi = PixelRect {
        x: 5,
        y: 4,
        width: 20,
        height: 15,
    };
    assert_eq!(
        erase_input_rect(&work, roi),
        PixelRect {
            x: 0,
            y: 0,
            width: 37,
            height: 31
        }
    );
    let roi = PixelRect {
        x: 1900,
        y: 1070,
        width: 20,
        height: 10,
    };
    assert_eq!(
        erase_input_rect(&work, roi),
        PixelRect {
            x: 1888,
            y: 1058,
            width: 32,
            height: 22
        }
    );
}

#[test]
fn refresh_rejects_wrong_background_without_changing_region() {
    let mut workspace = telea::Workspace::default();
    let work = photo(60, 40);
    let mut region = PreparedRegion {
        bbox: Rect {
            left: 10.0,
            top: 10.0,
            right: 30.0,
            bottom: 30.0,
        },
        roi: PixelRect {
            x: 5,
            y: 5,
            width: 30,
            height: 30,
        },
        recovered: GrayImage::new(30, 30),
        core: GrayImage::new(30, 30),
        glyph_size: 20.0,
        source_lines: 1,
        fill: [1, 2, 3],
        erase: None,
        mask_ms: 17.0,
        erase_ms: 19.0,
    };
    assert_eq!(
        refresh_erase(&work, &mut region, &RgbImage::new(59, 40), &mut workspace).unwrap_err(),
        "photo_erase_source_dimensions"
    );
    assert_eq!(region.mask_ms, 17.0);
    assert_eq!(region.erase_ms, 19.0);
    assert!(region.erase.is_none());
}

#[test]
#[ignore = "requires controlled overlapping sequential OpenCV references"]
fn sequential_telea_reference_and_wider_refresh_preserve_committed_context() {
    let mut workspace = telea::Workspace::default();
    let root = PathBuf::from(
        std::env::var_os("PURI_PHOTO340_REFERENCE").expect("reference fixture directory"),
    );
    let original = Arc::new(image::open(root.join("seq_input.png")).unwrap().into_rgb8());
    let work = WorkingPhoto {
        pixels: original.clone(),
        scale_x: 1.0,
        scale_y: 1.0,
        reference_scale: 1.0,
    };
    let steps: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("sequential.json")).unwrap()).unwrap();
    let roi = |index: usize| {
        let a = steps[index]["roi"].as_array().unwrap();
        PixelRect {
            x: a[0].as_u64().unwrap() as u32,
            y: a[1].as_u64().unwrap() as u32,
            width: a[2].as_u64().unwrap() as u32,
            height: a[3].as_u64().unwrap() as u32,
        }
    };
    let first_core = image::open(root.join("seq0_core.png"))
        .unwrap()
        .into_luma8();
    let second_core = image::open(root.join("seq1_core.png"))
        .unwrap()
        .into_luma8();
    let first_patch = erase_patch(&work, roi(0), &dilate(&first_core, 1, true), &original, &mut workspace).unwrap();
    let hidden_patch =
        erase_patch(&work, roi(1), &dilate(&second_core, 1, true), &original, &mut workspace).unwrap();
    let mut committed = (*original).clone();
    apply_erase(&mut committed, &first_patch);
    let first_expected = image::open(root.join("seq0_expected.png"))
        .unwrap()
        .into_rgb8();
    assert_eq!(committed.as_raw(), first_expected.as_raw());
    let second_expected = image::open(root.join("seq1_expected.png"))
        .unwrap()
        .into_rgb8();
    let mut stale_result = committed.clone();
    apply_erase(&mut stale_result, &hidden_patch);
    assert_ne!(
        stale_result.as_raw(),
        second_expected.as_raw(),
        "fixture must distinguish original from committed Telea context"
    );
    let reference_patch =
        erase_patch(&work, roi(1), &dilate(&second_core, 1, true), &committed, &mut workspace).unwrap();
    let mut reference_result = committed.clone();
    apply_erase(&mut reference_result, &reference_patch);
    assert_eq!(reference_result.as_raw(), second_expected.as_raw());
    let wider_mask = dilate(&second_core, 2, true);
    let expected_patch = erase_patch(&work, roi(1), &wider_mask, &committed, &mut workspace).unwrap();
    let stale_patch = erase_patch(&work, roi(1), &wider_mask, &original, &mut workspace).unwrap();
    let mut expected_result = committed.clone();
    apply_erase(&mut expected_result, &expected_patch);
    let mut stale_wider_result = committed.clone();
    apply_erase(&mut stale_wider_result, &stale_patch);
    assert_ne!(stale_wider_result.as_raw(), expected_result.as_raw());
    let mut second = PreparedRegion {
        bbox: Rect {
            left: 45.0,
            top: 35.0,
            right: 60.0,
            bottom: 50.0,
        },
        roi: roi(1),
        recovered: second_core.clone(),
        core: second_core.clone(),
        glyph_size: 20.0,
        source_lines: 1,
        fill: [7, 8, 9],
        erase: Some(hidden_patch),
        mask_ms: 17.0,
        erase_ms: 19.0,
    };
    refresh_erase(&work, &mut second, &committed, &mut workspace).unwrap();
    assert_eq!(second.core, second_core);
    assert_eq!(second.fill, [7, 8, 9]);
    assert_eq!(second.mask_ms, 17.0);
    assert!(second.erase_ms > 19.0);
    apply_erase(&mut committed, second.erase.as_ref().unwrap());
    let differences = committed
        .as_raw()
        .iter()
        .zip(expected_result.as_raw())
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("Sequential overlapping erase: {differences} differing channels");
    assert_eq!(differences, 0);
    assert_eq!(original.as_raw(), work.pixels.as_raw());
}

#[test]
fn portrait_photos_fit_the_default_bounds_turned_upright_with_short_side_scale() {
    for (source, expected) in [([3840, 2160], [1920, 1080]), ([2160, 3840], [1080, 1920]), ([1440, 2048], [1080, 1536])] {
        let work = WorkingPhoto::new(Arc::new(RgbImage::new(source[0], source[1])), [1920, 1080]).unwrap();
        assert_eq!(work.pixels.dimensions(), (expected[0], expected[1]));
        assert!((work.reference_scale - expected[0].min(expected[1]) as f32 / 1440.0).abs() < 0.00001);
    }
}

#[test]
fn telea_keeps_owned_storage_and_resets_workspace_across_masks_sizes_and_radii() {
    let mut workspace = telea::Workspace::default();
    for (width, height, radius, masked) in [
        (31, 23, 5, true),
        (9, 7, 1, true),
        (13, 19, 8, true),
        (5, 3, 4, false),
        (31, 23, 3, true),
    ] {
        let source = RgbImage::from_fn(width, height, |x, y| {
            Rgb([
                ((x * 17 + y * 7) % 251) as u8,
                ((y * 23 + x * 3) % 251) as u8,
                ((x * y + 19) % 251) as u8,
            ])
        });
        let mask = GrayImage::from_fn(width, height, |x, y| {
            Luma([if masked && (x + 2 * y) % 7 < 2 { 13 } else { 0 }])
        });
        let original_mask = mask.clone();
        let expected = telea::inpaint(
            source.clone(),
            &mask,
            [0, 0],
            radius,
            &mut telea::Workspace::default(),
        )
        .unwrap();
        let owned = source.clone();
        let allocation = owned.as_raw().as_ptr();
        let actual = telea::inpaint(owned, &mask, [0, 0], radius, &mut workspace).unwrap();
        assert_eq!(actual.as_raw().as_ptr(), allocation);
        assert_eq!(actual, expected);
        assert_eq!(mask, original_mask);
        for (x, y, pixel) in actual.enumerate_pixels() {
            if mask.get_pixel(x, y)[0] == 0 {
                assert_eq!(pixel, source.get_pixel(x, y));
            }
        }
    }
}

#[test]
fn telea_inset_mask_matches_explicit_padding_at_interior_and_edges() {
    let source = RgbImage::from_fn(21, 15, |x, y| {
        Rgb([(x * 11 + y * 7) as u8, (y * 17) as u8, (x * y) as u8])
    });
    let mut workspace = telea::Workspace::default();
    for (offset, radius, masked) in [
        ([5, 3], 4, true),
        ([14, 9], 2, true),
        ([5, 3], 4, false),
        ([0, 0], 3, true),
    ] {
        let mask = GrayImage::from_fn(7, 6, |x, y| {
            Luma([if masked && (x + y * 2) % 5 < 2 { 13 } else { 0 }])
        });
        let mut padded = GrayImage::new(source.width(), source.height());
        imageops::replace(&mut padded, &mask, i64::from(offset[0]), i64::from(offset[1]));
        let expected =
            telea::inpaint(source.clone(), &padded, [0, 0], radius, &mut workspace).unwrap();
        let actual = telea::inpaint(source.clone(), &mask, offset, radius, &mut workspace).unwrap();
        assert_eq!(actual, expected, "mask at {offset:?}, radius {radius}");
    }
}

#[test]
fn refreshed_erase_alpha_compares_unchanged_pixels_to_current_global_background() {
    let roi = PixelRect { x: 40, y: 30, width: 12, height: 10 };
    let core = GrayImage::from_fn(roi.width, roi.height, |x, y| {
        Luma([if (3..9).contains(&x) && (2..8).contains(&y) { 255 } else { 0 }])
    });
    let original = Arc::new(RgbImage::from_fn(80, 60, |x, y| {
        if (43..49).contains(&x) && (32..38).contains(&y) {
            Rgb([0, 0, 0])
        } else {
            Rgb([160, 180, 200])
        }
    }));
    let work = WorkingPhoto {
        pixels: original.clone(),
        scale_x: 1.0,
        scale_y: 1.0,
        reference_scale: 1.0,
    };
    let original_snapshot = (*original).clone();
    let mut workspace = telea::Workspace::default();
    let mask = dilate(&core, erase_radius(20.0, work.reference_scale), true);
    let prepared = erase_patch(&work, roi, &mask, &original, &mut workspace).unwrap();
    assert!(prepared.pixels.pixels().any(|pixel| pixel[3] != 0));
    let mut region = PreparedRegion {
        bbox: Rect { left: 43.0, top: 32.0, right: 49.0, bottom: 38.0 },
        roi,
        core: core.clone(),
        recovered: core.clone(),
        glyph_size: 20.0,
        source_lines: 1,
        fill: [7, 8, 9],
        erase: Some(prepared),
        mask_ms: 17.0,
        erase_ms: 19.0,
    };
    let background = RgbImage::from_fn(80, 60, |x, y| {
        Rgb(if x < roi.width && y < roi.height { [90, 80, 70] } else { [0, 0, 0] })
    });
    let background_snapshot = background.clone();
    refresh_erase(&work, &mut region, &background, &mut workspace).unwrap();
    let refreshed = region.erase.as_ref().unwrap();
    assert_eq!(refreshed.rect, roi);
    assert!(refreshed.pixels.pixels().all(|pixel| pixel.0 == [0, 0, 0, 0]));
    assert_eq!(region.core, core);
    assert_eq!(region.fill, [7, 8, 9]);
    assert_eq!(region.mask_ms, 17.0);
    assert!(region.erase_ms > 19.0);
    assert_eq!(background, background_snapshot);
    assert_eq!(*original, original_snapshot);
}

#[test]
fn recovery_follows_owned_lines_past_a_short_box_but_leaves_neighbor_lines() {
    let roi = PixelRect {
        x: 100,
        y: 100,
        width: 200,
        height: 80,
    };
    let bbox = Rect {
        left: 120.0,
        top: 110.0,
        right: 220.0,
        bottom: 130.0,
    };
    let glyph = |x: u32| (x % 20) < 14;
    let foreground = GrayImage::from_fn(roi.width, roi.height, |x, y| {
        let own_line = (12..28).contains(&y) && (20..170).contains(&x) && glyph(x);
        let detached = (12..28).contains(&y) && (178..192).contains(&x);
        let neighbor = (40..56).contains(&y) && (20..170).contains(&x) && glyph(x);
        Luma([if own_line || detached || neighbor { 255 } else { 0 }])
    });
    let core = clipped_core(&foreground, roi, bbox);
    let recovered = recover_owned_lines(&foreground, &core, 20.0, false);
    assert_ne!(recovered.get_pixel(150, 20)[0], 0, "glyph past the box on the same line");
    assert_ne!(recovered.get_pixel(185, 20)[0], 0, "detached glyph continuing the line");
    assert_eq!(recovered.get_pixel(30, 48)[0], 0, "line below belongs to another block");
    assert_ne!(recovered.get_pixel(30, 20)[0], 0);
}

fn prepared(core: GrayImage, bbox: Rect, fill: [u8; 3]) -> PreparedRegion {
    let (width, height) = core.dimensions();
    PreparedRegion {
        bbox,
        roi: PixelRect {
            x: 0,
            y: 0,
            width,
            height,
        },
        glyph_size: bbox.width().min(bbox.height()),
        source_lines: 1,
        recovered: core.clone(),
        core,
        fill,
        erase: None,
        mask_ms: 0.0,
        erase_ms: 0.0,
    }
}

#[test]
fn a_kept_label_survives_even_when_the_next_erase_patch_crosses_it() {
    let mut patch = ErasePatch {
        rect: PixelRect {
            x: 100,
            y: 40,
            width: 12,
            height: 10,
        },
        pixels: RgbaImage::from_pixel(12, 10, Rgba([10, 20, 30, 255])),
    };
    patch.protect(&[
        Rect {
            left: 97.0,
            top: 45.5,
            right: 104.3,
            bottom: 52.5,
        },
        Rect {
            left: 120.0,
            top: 20.0,
            right: 150.0,
            bottom: 32.0,
        },
    ]);
    for (x, y, p) in patch.pixels.enumerate_pixels() {
        assert_eq!(&p.0[..3], &[10, 20, 30]);
        assert_eq!(p[3] == 0, x < 5 && y >= 5);
    }
}

#[test]
fn numbered_rows_preserve_matching_printed_numbers_only_across_a_clear_gap() {
    let mut page = photo(360, 90);
    let pixels = Arc::make_mut(&mut page.pixels);
    for y in 18..54 {
        for x in 20..38 {
            pixels.put_pixel(x, y, Rgb([250, 186, 83]));
        }
        for x in 65..300 {
            if (x - 65) % 34 < 9 {
                pixels.put_pixel(x, y, Rgb([245, 245, 245]));
            }
        }
    }
    let core = GrayImage::from_fn(360, 90, |x, y| {
        Luma([
            if (65..290).contains(&x) && (18..54).contains(&y) && (x - 65) % 34 < 9 {
                255
            } else {
                0
            },
        ])
    });
    let mut region = prepared(
        core,
        Rect {
            left: 18.0,
            top: 16.0,
            right: 310.0,
            bottom: 56.0,
        },
        [245; 3],
    );
    assert!(preserve_number(&page, &mut region, "1 始める", "2 Start").is_none());
    assert!(preserve_number(&page, &mut region, "1 始める", "Start").is_none());
    assert_eq!(region.bbox.left, 18.0);
    let (kept, body) = preserve_number(&page, &mut region, "1 始める", "1 Start").unwrap();
    assert!(kept.left <= 20.0 && (38.0..65.0).contains(&kept.right));
    assert_eq!(body, "Start");
    assert_eq!(region.bbox.left, 65.0);
}

#[test]
fn row_alignment_corrects_a_missed_baseline_without_choosing_a_small_neighbor() {
    let roi = PixelRect {
        x: 40,
        y: 60,
        width: 250,
        height: 58,
    };
    let bbox = Rect {
        left: 50.0,
        top: 80.0,
        right: 280.0,
        bottom: 100.0,
    };
    let mask = GrayImage::from_fn(250, 58, |x, y| {
        let text = (7..23).contains(&y) && x % 12 < 7;
        let mark = (31..48).contains(&y) && (150..156).contains(&x);
        Luma([if text || mark { 255 } else { 0 }])
    });
    let shifted = lettering::align_row(roi, bbox, &mask);
    assert_eq!(shifted.top, 65.0);
    assert_eq!(shifted.bottom, 85.0);
    assert_eq!(
        lettering::align_row(roi, bbox, &GrayImage::new(250, 58)),
        bbox
    );
}

#[test]
fn a_center_gutter_is_reserved_only_if_there_is_lettering_on_both_sides() {
    let page = photo(700, 300);
    let bbox = Rect {
        left: 100.5,
        top: 50.0,
        right: 599.5,
        bottom: 200.0,
    };
    let roi = PixelRect {
        x: 90,
        y: 40,
        width: 520,
        height: 170,
    };
    let mask = GrayImage::from_fn(520, 170, |x, y| {
        Luma([
            if (10..160).contains(&y) && ((11..181).contains(&x) || (340..509).contains(&x)) {
                255
            } else {
                0
            },
        ])
    });
    let [left, right] = panels(&page, roi, bbox, &mask).unwrap();
    assert!(left.right < 300.0 && right.left > 400.0);
    let full = GrayImage::from_pixel(520, 170, Luma([255]));
    assert!(panels(&page, roi, bbox, &clipped_core(&full, roi, bbox)).is_none());
    let one = GrayImage::from_fn(520, 170, |x, y| {
        if x < 220 {
            *mask.get_pixel(x, y)
        } else {
            Luma([0])
        }
    });
    assert!(panels(&page, roi, bbox, &one).is_none());
}

#[test]
fn a_dominant_vertical_strip_does_not_grant_ownership_of_a_central_illustration() {
    let page = photo(400, 600);
    let bbox = Rect {
        left: 0.0,
        top: 0.0,
        right: 400.0,
        bottom: 600.0,
    };
    let roi = PixelRect {
        x: 0,
        y: 0,
        width: 400,
        height: 600,
    };
    let strip = |both| {
        GrayImage::from_fn(400, 600, |x, y| {
            let title = (x < 95 || (both && x > 305)) && y % 80 < 65;
            let detail = (196..199).contains(&x) && (250..260).contains(&y);
            Luma([if title || detail { 255 } else { 0 }])
        })
    };
    let edge = lettering::display_strip(&page, roi, bbox, &strip(false), [0; 3]).unwrap();
    assert_eq!(edge.left, 0.0);
    assert!(edge.right < 150.0);
    assert!(lettering::display_strip(&page, roi, bbox, &strip(true), [0; 3]).is_none());
}

#[test]
fn a_flat_margin_stops_inpaint_bleed_without_changing_unrelated_pixels() {
    let mut page = photo(160, 400);
    let border = [30, 80, 170];
    let paper = [253, 248, 220];
    let pixels = Arc::make_mut(&mut page.pixels);
    for (x, y, p) in pixels.enumerate_pixels_mut() {
        *p = Rgb(if x < 22 {
            [10, 10, 10]
        } else if x < 38 || (x < 66 && y % 48 < 19) {
            border
        } else {
            paper
        });
    }
    let core = GrayImage::from_fn(160, 400, |x, y| {
        Luma([if (39..64).contains(&x) && y % 48 < 16 {
            255
        } else {
            0
        }])
    });
    let mut region = prepared(
        core,
        Rect {
            left: 36.0,
            top: 5.0,
            right: 74.0,
            bottom: 394.0,
        },
        border,
    );
    let mut workspace = Workspace::default();
    refresh_erase(&page, &mut region, &page.pixels, &mut workspace).unwrap();
    let mut result = (*page.pixels).clone();
    apply_erase(&mut result, region.erase.as_ref().unwrap());
    assert_eq!(result.get_pixel(36, 101).0, border);
    for x in [39, 56] {
        assert!((0..3).all(|i| result.get_pixel(x, 101)[i].abs_diff(paper[i]) <= 12));
    }
    assert_eq!(result.get_pixel(24, 101).0, border);
    assert_eq!(result.get_pixel(100, 101).0, paper);
    let mut busy = (*page.pixels).clone();
    for y in 0..400 {
        for x in 74..100 {
            busy.put_pixel(x, y, Rgb(if y % 2 == 0 { border } else { paper }));
        }
    }
    let mut mask = region.core.clone();
    assert!(ink::border_samples(&busy, &mut region, &mut mask).is_empty());
    assert_eq!(mask, region.core);
}

#[test]
fn caption_opens_only_a_flat_inset_in_a_kept_logo() {
    let mut page = photo(1000, 500);
    let pixels = Arc::make_mut(&mut page.pixels);
    for (x, y, p) in pixels.enumerate_pixels_mut() {
        *p = if (100..256).contains(&x) && (198..214).contains(&y) {
            Rgb([234; 3])
        } else {
            Rgb([20; 3])
        };
    }
    let bbox = Rect {
        left: 110.0,
        top: 198.0,
        right: 250.0,
        bottom: 214.0,
    };
    let core = GrayImage::from_fn(1000, 500, |x, y| {
        Luma([if (118..238).contains(&x) && (200..212).contains(&y) {
            255
        } else {
            0
        }])
    });
    let logo = Rect {
        left: 50.0,
        top: 120.0,
        right: 350.0,
        bottom: 260.0,
    };
    let mut label = prepared(core.clone(), bbox, [30; 3]);
    let pieces = inset_caption(&page, &mut label, &[logo]).unwrap();
    assert_eq!(pieces.len(), 4);
    assert_eq!(
        label.bbox,
        Rect {
            left: 100.0,
            top: 198.0,
            right: 256.0,
            bottom: 214.0
        }
    );
    let area = |b: &Rect| b.width() * b.height();
    assert_eq!(
        pieces.iter().map(area).sum::<f32>() + area(&label.bbox),
        area(&logo)
    );
    assert!(pieces
        .iter()
        .all(|b| b.right <= 100.0 || b.left >= 256.0 || b.bottom <= 198.0 || b.top >= 214.0));
    for x in 146..172 {
        Arc::make_mut(&mut page.pixels).put_pixel(x, 199, Rgb([30; 3]));
    }
    let mut label = prepared(core, bbox, [30; 3]);
    assert!(inset_caption(&page, &mut label, &[logo]).is_none());
    assert_eq!(label.bbox, bbox);
}

#[test]
fn a_missing_band_needs_strong_neighboring_text_and_a_plausible_gap() {
    let page = photo(800, 600);
    let roi = PixelRect {
        x: 75,
        y: 60,
        width: 600,
        height: 450,
    };
    let title = Rect {
        left: 90.0,
        top: 80.0,
        right: 620.0,
        bottom: 280.0,
    };
    let subtitle = GrayImage::from_fn(600, 450, |x, y| {
        Luma([if x % 24 < 15 && (150..205).contains(&y) {
            255
        } else {
            0
        }])
    });
    let above = lettering::missed_band(&page, roi, title, &subtitle, 1).unwrap();
    assert_eq!(above.top, title.top);
    assert!(above.bottom <= 210.0);
    assert!(lettering::missed_band(&page, roi, title, &GrayImage::new(600, 450), 1).is_none());
    let body = Rect {
        left: 90.0,
        top: 80.0,
        right: 270.0,
        bottom: 480.0,
    };
    let rows = |missing| {
        GrayImage::from_fn(600, 450, |x, y| {
            let missing = missing && (180..220).contains(&y);
            Luma([if x % 14 < 9 && y % 40 < 20 && !missing {
                255
            } else {
                0
            }])
        })
    };
    assert!(lettering::missed_band(&page, roi, body, &rows(false), 10).is_none());
    let band = lettering::missed_band(&page, roi, body, &rows(true), 10).unwrap();
    assert!(band.top <= 260.0 && band.bottom >= 280.0);
}

#[test]
fn two_tone_ink_on_flat_paper_does_not_erase_a_crossing_illustration() {
    let mut page = photo(350, 240);
    let (fill, rim, paper, drawing) = (
        [242, 242, 239],
        [50, 51, 52],
        [170, 202, 237],
        [71, 85, 104],
    );
    let core = GrayImage::from_fn(350, 240, |x, y| {
        Luma([if (50..265).contains(&x) && (50..190).contains(&y) {
            255
        } else {
            0
        }])
    });
    let region = prepared(
        core,
        Rect {
            left: 50.0,
            top: 50.0,
            right: 265.0,
            bottom: 190.0,
        },
        rim,
    );
    let mask = dilate(&region.core, 4, true);
    for (x, y, p) in Arc::make_mut(&mut page.pixels).enumerate_pixels_mut() {
        *p = Rgb(if (160..185).contains(&x) && y >= 149 {
            drawing
        } else if (61..254).contains(&x) && (61..179).contains(&y) {
            fill
        } else if region.core.get_pixel(x, y)[0] != 0 {
            rim
        } else {
            paper
        });
    }
    let dirty = RgbaImage::from_fn(350, 240, |x, y| Rgba([61, 74, 96, mask.get_pixel(x, y)[0]]));
    let mut patch = ErasePatch {
        rect: region.roi,
        pixels: dirty.clone(),
    };
    ink::suppress_bleed(&page, &page.pixels, &region, &mask, &mut patch);
    let mut output = (*page.pixels).clone();
    apply_erase(&mut output, &patch);
    assert_eq!(output.get_pixel(80, 130).0, paper);
    assert_eq!(output.get_pixel(51, 130).0, paper);
    assert_eq!(output.get_pixel(172, 177).0, drawing);
    assert_eq!(output.get_pixel(172, 194).0, drawing);
    assert!(patch
        .pixels
        .pixels()
        .zip(mask.pixels())
        .all(|(p, m)| p[3] == 0 || m[0] != 0));
    let mut mixed = (*page.pixels).clone();
    for (x, y, p) in mixed.enumerate_pixels_mut() {
        if mask.get_pixel(x, y)[0] == 0 && (x + y) % 2 == 0 {
            *p = Rgb([170, 34, 74]);
        }
    }
    patch.pixels = dirty.clone();
    ink::suppress_bleed(&page, &mixed, &region, &mask, &mut patch);
    assert_eq!(patch.pixels, dirty);
}

#[test]
fn tall_body_copy_keeps_horizontal_ownership_without_rotating_a_real_sign() {
    let bbox = Rect {
        left: 0.0,
        top: 0.0,
        right: 140.0,
        bottom: 650.0,
    };
    let rows = GrayImage::from_fn(140, 650, |_, y| Luma([if y % 65 < 44 { 255 } else { 0 }]));
    let (vertical, glyph) = lettering::recovery_geometry(&rows, bbox, 14.0, 10);
    assert!(!vertical);
    assert!(glyph > 40.0 && glyph < 65.0);
    let sign = GrayImage::from_fn(140, 650, |x, _| Luma([if x % 46 < 40 { 255 } else { 0 }]));
    assert_eq!(
        lettering::recovery_geometry(&sign, bbox, 14.0, 10),
        (true, 14.0)
    );
}

#[test]
fn solid_ink_reconstruction_requires_support_and_stays_inside_the_lettering() {
    let mut page = photo(460, 640);
    let roi = PixelRect {
        x: 0,
        y: 0,
        width: 460,
        height: 640,
    };
    let bounds = Rect {
        left: 35.0,
        top: 50.0,
        right: 135.0,
        bottom: 550.0,
    };
    let color = [34, 41, 58];
    let mask = GrayImage::from_fn(460, 640, |x, y| {
        Luma([
            if (35..125).contains(&x) && (50..550).contains(&y) && y % 60 < 50 {
                255
            } else {
                0
            },
        ])
    });
    for (x, y, p) in Arc::make_mut(&mut page.pixels).enumerate_pixels_mut() {
        *p = Rgb(
            if ((35..136).contains(&x) || x > 160) && (50..550).contains(&y) && y % 60 < 50 {
                color
            } else {
                [232; 3]
            },
        );
    }
    let mut strokes = mask.clone();
    lettering::recover_strokes(&page, roi, bounds, &mask, color, &mut strokes);
    assert_eq!(strokes.get_pixel(130, 81)[0], 255);
    assert_eq!(strokes.get_pixel(161, 81)[0], 0);
    let mut other = mask.clone();
    lettering::recover_strokes(&page, roi, bounds, &mask, [192, 83, 66], &mut other);
    assert_eq!(other, mask);
}

#[test]
fn a_short_paragraph_box_can_recover_matching_rows_but_not_a_stray_label() {
    let mut page = photo(1800, 1000);
    let bounds = Rect {
        left: 220.0,
        top: 300.0,
        right: 380.0,
        bottom: 332.0,
    };
    for y in 300..372 {
        for x in 222..360 {
            if y % 20 < 12 && x % 10 < 7 {
                Arc::make_mut(&mut page.pixels).put_pixel(x, y, Rgb([235; 3]));
            }
        }
    }
    let recovered = print::printed_rows(&page, bounds, 4).unwrap();
    assert!(recovered.top <= 300.0 && recovered.bottom >= 372.0);
    assert_eq!(
        (recovered.left, recovered.right),
        (bounds.left, bounds.right)
    );
    assert!(print::printed_rows(&page, recovered, 4).is_none());
    for y in 360..372 {
        for x in 246..360 {
            Arc::make_mut(&mut page.pixels).put_pixel(x, y, Rgb([0; 3]));
        }
    }
    assert!(print::printed_rows(&page, bounds, 4).is_none());
}

#[test]
fn a_second_vertical_column_needs_matching_ink_and_an_unambiguous_side() {
    let page = photo(600, 900);
    let roi = PixelRect {
        x: 180,
        y: 70,
        width: 210,
        height: 760,
    };
    let area = Rect {
        left: 245.0,
        top: 100.0,
        right: 325.0,
        bottom: 800.0,
    };
    let letters = |both| {
        GrayImage::from_fn(roi.width, roi.height, |x, y| {
            let middle = (70..133).contains(&x) && (45..524).contains(&y);
            let neighbors = ((10..50).contains(&x) || (both && (160..200).contains(&x)))
                && (230..720).contains(&y);
            Luma([if (middle || neighbors) && y % 60 < 46 {
                255
            } else {
                0
            }])
        })
    };
    let pair = lettering::paired_columns(&page, roi, area, &letters(false), [0; 3]).unwrap();
    assert_eq!(
        pair,
        Rect {
            left: 180.0,
            ..area
        }
    );
    assert!(lettering::paired_columns(&page, roi, area, &letters(false), [190; 3]).is_none());
    assert!(lettering::paired_columns(&page, roi, area, &letters(true), [0; 3]).is_none());
}

#[test]
fn printed_rows_stop_at_a_clean_margin_and_do_not_claim_an_adjacent_panel() {
    let mut page = photo(1200, 800);
    let area = Rect {
        left: 200.0,
        top: 300.0,
        right: 465.0,
        bottom: 420.0,
    };
    let pixels = Arc::make_mut(&mut page.pixels);
    pixels.fill(242);
    for y in 300..420 {
        for x in 210..528 {
            if y % 30 < 18 && x % 12 < 8 {
                pixels.put_pixel(x, y, Rgb([27; 3]));
            }
        }
    }
    let longer = print::text_bounds(&page, area, 4);
    assert!((522.0..=530.0).contains(&longer.right));
    assert_eq!(
        longer,
        Rect {
            right: longer.right,
            ..area
        }
    );
    let pixels = Arc::make_mut(&mut page.pixels);
    for y in 300..420 {
        for x in 526..620 {
            pixels.put_pixel(x, y, Rgb([71, 130, 165]));
        }
    }
    assert_eq!(print::text_bounds(&page, area, 4), area);
    for y in 330..420 {
        for x in 457..620 {
            Arc::make_mut(&mut page.pixels).put_pixel(x, y, Rgb([242; 3]));
        }
    }
    assert_eq!(print::text_bounds(&page, area, 4), area);
}

#[test]
fn pale_titles_recover_a_consistent_nearby_edge_without_erasing_distant_artwork() {
    let mut page = photo(680, 420);
    let bounds = Rect {
        left: 100.0,
        top: 100.0,
        right: 540.0,
        bottom: 260.0,
    };
    let core = GrayImage::from_fn(680, 420, |x, y| {
        Luma([if (170..460).contains(&x) && (110..248).contains(&y) {
            255
        } else {
            0
        }])
    });
    let (rim, fill) = ([128, 119, 102], [214, 216, 217]);
    let mut region = prepared(core, bounds, fill);
    for (x, _, p) in Arc::make_mut(&mut page.pixels).enumerate_pixels_mut() {
        *p = Rgb(if x % 24 < 3 { rim } else { fill });
    }
    let levels = lettering::faint_display(&page, region.roi, bounds, &region.core).unwrap();
    assert!(levels[216] > levels[128] + 120);
    assert_eq!(ink::muted_outline(&page, &region), Some((fill, rim)));
    ink::recover_outline(&page, &mut region);
    assert_ne!(region.recovered.get_pixel(168, 120)[0], 0);
    assert_eq!(region.recovered.get_pixel(120, 120)[0], 0);
    Arc::make_mut(&mut page.pixels).fill(201);
    assert!(lettering::faint_display(&page, region.roi, bounds, &region.core).is_none());
    assert!(ink::muted_outline(&page, &region).is_none());
}

#[test]
fn soft_letter_edges_are_cleaned_on_smooth_stock_without_flattening_the_surrounding_image() {
    let mut page = photo(600, 450);
    let bounds = Rect {
        left: 110.0,
        top: 140.0,
        right: 490.0,
        bottom: 300.0,
    };
    let mut core = GrayImage::new(600, 450);
    for (x, y, p) in Arc::make_mut(&mut page.pixels).enumerate_pixels_mut() {
        let on_paper = Rgb([130 + (x / 50) as u8, 65, 62]);
        *p = if (190..228).contains(&x) && (155..285).contains(&y) {
            core.put_pixel(x, y, Luma([255]));
            Rgb([255; 3])
        } else if (182..236).contains(&x) && (147..293).contains(&y) {
            Rgb([223, 192, 157])
        } else {
            on_paper
        };
    }
    let mut region = prepared(core, bounds, [255; 3]);
    let mut workspace = telea::Workspace::default();
    refresh_erase(&page, &mut region, &page.pixels, &mut workspace).unwrap();
    for x in [184, 210, 232] {
        let c = region.backdrop(&page, x, 220).unwrap();
        assert!(c[0].abs_diff(134) <= 8 && c[1].abs_diff(65) <= 8);
    }
    let erased = &region.erase.as_ref().unwrap().pixels;
    assert_eq!(erased.get_pixel(170, 220)[3], 0);
    assert_eq!(erased.get_pixel(260, 220)[3], 0);
    for (x, _, p) in Arc::make_mut(&mut page.pixels).enumerate_pixels_mut() {
        if x < 100 {
            *p = Rgb([30, 175, 229]);
        }
    }
    assert!(!ink::smooth_paper(&page, &region));
}
