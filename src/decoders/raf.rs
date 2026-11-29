use std::f32::NAN;

use crate::decoders::*;
use crate::decoders::tiff::*;
use crate::decoders::basics::*;

#[derive(Debug, Clone)]
pub struct RafDecoder<'a> {
  buffer: &'a [u8],
  rawloader: &'a RawLoader,
  tiff: TiffIFD<'a>,
}

impl<'a> RafDecoder<'a> {
  pub fn new(buf: &'a [u8], tiff: TiffIFD<'a>, rawloader: &'a RawLoader) -> RafDecoder<'a> {
    RafDecoder {
      buffer: buf,
      tiff: tiff,
      rawloader: rawloader,
    }
  }
}

impl<'a> Decoder for RafDecoder<'a> {
  fn image(&self, dummy: bool) -> Result<RawImage,String> {
    let mut camera = self.rawloader.check_supported(&self.tiff)?;
    let raw = fetch_ifd!(&self.tiff, Tag::RafOffsets);
    let (width,height) = if raw.has_entry(Tag::RafImageWidth) {
      (fetch_tag!(raw, Tag::RafImageWidth).get_usize(0),
       fetch_tag!(raw, Tag::RafImageLength).get_usize(0))
    } else {
      let sizes = fetch_tag!(raw, Tag::ImageWidth);
      (sizes.get_usize(1), sizes.get_usize(0))
    };
    let offset = fetch_tag!(raw, Tag::RafOffsets).get_usize(0) + raw.start_offset();
    let bps = match raw.find_entry(Tag::RafBitsPerSample) {
      Some(val) => val.get_u32(0) as usize,
      None      => 16,
    };
    self.apply_dynamic_levels(&mut camera, bps);
    let src = &self.buffer[offset..];

    let image = if camera.find_hint("double_width") {
      // Some fuji SuperCCD cameras include a second raw image next to the first one
      // that is identical but darker to the first. The two combined can produce
      // a higher dynamic range image. Right now we're ignoring it.
      decode_16le_skiplines(src, width, height, dummy)
    } else if camera.find_hint("jpeg32") {
      if bps == 14 {
        decode_14be_msb32(src, width, height, dummy)
      } else {
        decode_12be_msb32(src, width, height, dummy)
      }
    } else {
      if src.len() < bps*width*height/8 {
        // Compressed RAF — find the Fuji compressed header (0x4953 signature)
        let mut comp_offset = None;
        for i in 0..src.len().saturating_sub(16).min(100000) {
          if src[i] == 0x49 && src[i+1] == 0x53 && (src[i+2] == 0 || src[i+2] == 1) && (src[i+3] == 0 || src[i+3] == 16) {
            comp_offset = Some(i);
            break;
          }
        }
        return match comp_offset {
          Some(off) => {
            let (image, raw_type) = fuji_compressed::decode_fuji_compressed(&src[off..], width, height, dummy)?;
            // The Fuji compressed decompressor always outputs pixels at a fixed
            // CFA phase (matching rawpy/libraw), which may differ from the phase
            // in rawloader's camera TOML. Override the CFA to match the
            // decompressor's output so downstream WB/demosaic use correct channels.
            camera.cfa = if raw_type == 16 {
              cfa::CFA::new("GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG")
            } else {
              cfa::CFA::new("RGGB")
            };
            // The decompressed output includes the full sensor with zero-filled
            // borders (optical black padding) that the TOML crops may not account
            // for. Detect and skip padding rows/columns (allowing small lossy
            // quantization noise well below the sensor black level).
            if !dummy {
              let threshold = dark_border_threshold(&camera);
              camera.crops = detect_dark_borders(&image, width, height, threshold);
            }
            ok_image(camera, width, height, self.get_wb()?, offset, bps, Encoding::Fuji, image)
              .map(|mut img| { img.fuji_lens = self.lens_tables(); img })
          },
          None => Err("RAF: Compressed but could not find Fuji compressed header".to_string()),
        };
      }
      match bps {
        12 => decode_12le(src, width, height, dummy),
        14 => decode_14le_unpacked(src, width, height, dummy),
        16 => {
          if self.tiff.little_endian() {
            decode_16le(src, width, height, dummy)
          } else {
            decode_16be(src, width, height, dummy)
          }
        },
        _ => {return Err(format!("RAF: Don't know how to decode bps {}", bps).to_string());},
      }
    };

    if camera.find_hint("fuji_rotation") || camera.find_hint("fuji_rotation_alt") {
      let (width, height, image) = RafDecoder::rotate_image(&image, &camera, width, height, dummy);
      Ok(RawImage {
        make: camera.make.clone(),
        model: camera.model.clone(),
        clean_make: camera.clean_make.clone(),
        clean_model: camera.clean_model.clone(),
        width: width,
        height: height,
        cpp: 1,
        wb_coeffs: self.get_wb()?,
        data: RawImageData::Integer(image),
        blacklevels: camera.blacklevels,
        whitelevels: camera.whitelevels,
        xyz_to_cam: camera.xyz_to_cam,
        cfa: camera.cfa.clone(),
        crops: [0,0,0,0],
        bps: bps,
        offset: offset,
        blackareas: Vec::new(),
        orientation: camera.orientation,
        encoding: Encoding::Fuji,
        // The tables and their frame describe the unrotated readout
        fuji_lens: None,
      })
    } else {
      if !dummy && !camera.find_hint("double_width") && !camera.find_hint("jpeg32") {
        let detected = detect_dark_borders(&image, width, height, 0);
        for i in 0..4 {
          camera.crops[i] = camera.crops[i].max(detected[i]);
        }
      }
      ok_image(camera, width, height, self.get_wb()?, offset, bps, Encoding::Fuji, image)
        .map(|mut img| { img.fuji_lens = self.lens_tables(); img })
    }
  }
}

impl<'a> RafDecoder<'a> {
  /// For multi-bitdepth cameras (e.g. 14-bit / 16-bit GFX 100 series) whose TOML leaves
  /// `whitepoint = 0`, derive whitelevels from `Tag::RafBitsPerSample` and blacklevels from
  /// `Tag::RafBlackLevel` (0xF00A).
  fn apply_dynamic_levels(&self, camera: &mut Camera, bps: usize) {
    if camera.whitelevels[0] == 0 {
      if bps > 0 && bps <= 16 {
        let wl = ((1u32 << bps) - 1) as u16;
        camera.whitelevels = [wl; 4];
      }
      if let Some(bl) = self.read_black_levels(&camera.cfa) {
        camera.blacklevels = bl;
      }
    }
  }

  fn read_black_levels(&self, cfa: &cfa::CFA) -> Option<[u16; 4]> {
    let entry = self.tiff.find_entry(Tag::RafBlackLevel)?;
    let side = match entry.count() {
      4 => 2,
      36 => 6,
      _ => return None,
    };
    let mut sum = [0u64; 4];
    let mut cnt = [0u64; 4];
    for y in 0..side {
      for x in 0..side {
        let c = cfa.color_at(y, x).min(3);
        sum[c] += entry.get_u32(y * side + x) as u64;
        cnt[c] += 1;
      }
    }
    let mut out = [0u16; 4];
    for c in 0..4 {
      if cnt[c] > 0 {
        out[c] = ((sum[c] + cnt[c] / 2) / cnt[c]) as u16;
      }
    }
    if cnt[3] == 0 {
      out[3] = out[1];
    }
    Some(out)
  }

  fn get_wb(&self) -> Result<[f32;4], String> {
    match self.tiff.find_entry(Tag::RafWBGRB) {
      Some(levels) => Ok([levels.get_f32(1), levels.get_f32(0), levels.get_f32(2), NAN]),
      None => {
        let levels = fetch_tag!(self.tiff, Tag::RafOldWB);
        Ok([levels.get_f32(1), levels.get_f32(0), levels.get_f32(3), NAN])
      },
    }
  }

  /// The camera's lens correction tables and the crop frame they refer to; None unless the
  /// file carries all three tables, as rationals with finite values
  fn lens_tables(&self) -> Option<FujiLensTables> {
    // get_f32 panics or reads out of bounds on most non-rational types, and a zero
    // denominator gives NaN or infinity, so either makes the table absent
    let values = |tag| self.tiff.find_entry(tag)
      .filter(|entry| entry.typ() == 5 || entry.typ() == 10)
      .map(|entry| (0..entry.count()).map(|i| entry.get_f32(i)).collect::<Vec<f32>>())
      .filter(|table| table.iter().all(|v| v.is_finite()));
    let distortion = values(Tag::RafGeometricDistortion)?;
    let ca = values(Tag::RafChromaticAberration)?;
    let vignetting = values(Tag::RafVignetting)?;

    // The frame comes from the RAF tag directory, which holds the full size (stored as
    // ImageWidth, height then width) next to the crop tags
    let mut frame = [0u16; 6];
    if let Some(dir) = self.tiff.find_first_ifd(Tag::RafCroppedSize) {
      for (i, tag) in [Tag::ImageWidth, Tag::RafCropTopLeft, Tag::RafCroppedSize].iter().enumerate() {
        if let Some(entry) = dir.find_entry(*tag) {
          frame[i*2] = entry.get_u16(0);
          frame[i*2+1] = entry.get_u16(1);
        }
      }
    }
    Some(FujiLensTables { distortion, ca, vignetting, frame })
  }

  fn rotate_image(src: &[u16], camera: &Camera, width: usize, height: usize, dummy: bool) -> (usize, usize, Vec<u16>) {
    let x = camera.crops[3];
    let y = camera.crops[0];
    let cropwidth = width - camera.crops[1] - x;
    let cropheight = height - camera.crops[2] - y;

    if camera.find_hint("fuji_rotation_alt") {
      let rotatedwidth = cropheight + cropwidth/2;
      let rotatedheight = rotatedwidth-1;

      let mut out: Vec<u16> = alloc_image_plain!(rotatedwidth, rotatedheight, dummy);
      if !dummy {
        for row in 0..cropheight {
          let inb = &src[(row+y)*width+x..];
          for col in 0..cropwidth {
            let out_row = rotatedwidth - (cropheight + 1 - row + (col >> 1));
            let out_col = ((col+1) >> 1) + row;
            out[out_row*rotatedwidth+out_col] = inb[col];
          }
        }
      }

      (rotatedwidth, rotatedheight, out)
    } else {
      let rotatedwidth = cropwidth + cropheight/2;
      let rotatedheight = rotatedwidth-1;

      let mut out: Vec<u16> = alloc_image_plain!(rotatedwidth, rotatedheight, dummy);
      if !dummy {
        for row in 0..cropheight {
          let inb = &src[(row+y)*width+x..];
          for col in 0..cropwidth {
            let out_row = cropwidth - 1 - col + (row>>1);
            let out_col = ((row+1) >> 1) + col;
            out[out_row*rotatedwidth+out_col] = inb[col];
          }
        }
      }

      (rotatedwidth, rotatedheight, out)
    }
  }
}


pub struct RafEncoder {
  original: Vec<u8>,
  bps: usize,
  offset: usize,
}

impl RafEncoder {
  pub fn new(original: Vec<u8>, bps: usize, offset: usize) -> RafEncoder {
    RafEncoder{
      original,
      bps,
      offset
    }
  }
}

impl Encoder for RafEncoder {
  fn encode(&self, new: Vec<u16>) -> Vec<u8> {
    let mut out = self.original.clone();
    // panic!("{}, {}", out.len(), new.len());
    let offset = self.offset;
    let n = new.len();
    let _ = n;
    for (i, value) in new.into_iter().enumerate() {
      let bytes = value.to_le_bytes();
      out[offset + i*2] = bytes[0];
      out[offset + i*2 + 1] = bytes[1];
    }
    out
  }
}

/// Maximum DN treated as zero-padded border noise under lossy compression.
/// Active Fuji sensor pixels sit near or above the black level (~64 for 14-bit GFX,
/// ~256 for 12-bit X-Trans / 16-bit GFX, ~1024 for 14-bit X-Trans, ~4096 for 16-bit GFX100 II),
/// whereas lossy padding rows stay near 0 (up to ~8 DN at 14-bit, ~48 DN at 16-bit).
fn dark_border_threshold(camera: &Camera) -> u16 {
  let min_black = camera.blacklevels[0].min(camera.blacklevels[1]).min(camera.blacklevels[2]);
  min_black / 4
}

/// Detect dark padding borders (top, right, bottom, left) where all pixels are `<= threshold`.
fn detect_dark_borders(image: &[u16], width: usize, height: usize, threshold: u16) -> [usize; 4] {
  if width == 0 || height == 0 || image.len() < width * height {
    return [0, 0, 0, 0];
  }
  let mut top_skip = 0;
  for y in 0..height.min(32) {
    if image[y * width..(y + 1) * width].iter().all(|&v| v <= threshold) {
      top_skip = y + 1;
    } else {
      break;
    }
  }
  if top_skip >= height {
    return [0, 0, 0, 0];
  }
  let mut bot_skip = 0;
  for y in (height.saturating_sub(32).max(top_skip)..height).rev() {
    if image[y * width..(y + 1) * width].iter().all(|&v| v <= threshold) {
      bot_skip = height - y;
    } else {
      break;
    }
  }
  if top_skip + bot_skip >= height {
    return [0, 0, 0, 0];
  }
  // Sample every 6th active row (aligned to X-Trans & Bayer CFA periods) for column checks.
  // GFX 50S/50R have 936-column right borders, so scan up to 1024 columns.
  let sample_rows: Vec<usize> = (top_skip..height - bot_skip).step_by(6).collect();
  let mut right_skip = 0;
  for x in (width.saturating_sub(1024)..width).rev() {
    if sample_rows.iter().all(|&y| image[y * width + x] <= threshold) {
      right_skip = width - x;
    } else {
      break;
    }
  }
  if right_skip >= width {
    return [0, 0, 0, 0];
  }
  let mut left_skip = 0;
  for x in 0..width.min(1024).min(width - right_skip) {
    if sample_rows.iter().all(|&y| image[y * width + x] <= threshold) {
      left_skip = x + 1;
    } else {
      break;
    }
  }
  if left_skip + right_skip >= width {
    return [0, 0, 0, 0];
  }
  [top_skip, right_skip, bot_skip, left_skip]
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn detects_exact_zero_borders() {
    let (w, h) = (300, 60);
    let mut img = vec![0u16; w * h];
    for y in 5..h - 7 {
      for x in 4..w - 120 {
        img[y * w + x] = 1024;
      }
    }
    assert_eq!(detect_dark_borders(&img, w, h, 0), [5, 120, 7, 4]);
  }

  #[test]
  fn detects_wide_gfx50_right_border() {
    let (w, h) = (1200, 30);
    let mut img = vec![0u16; w * h];
    for y in 0..h - 2 {
      for x in 0..w - 936 {
        img[y * w + x] = 65;
      }
    }
    assert_eq!(detect_dark_borders(&img, w, h, 0), [0, 936, 2, 0]);
  }

  #[test]
  fn detects_lossy_compressed_borders_with_quantization_noise() {
    let (w, h) = (300, 60);
    let mut img = vec![0u16; w * h];
    for y in 5..h - 7 {
      for x in 0..w - 120 {
        img[y * w + x] = 1024;
      }
    }
    // Simulate lossy quantization leakage into top border row 4 and bottom border rows.
    for x in 0..w - 120 {
      img[4 * w + x] = 1;
      img[(h - 7) * w + x] = 5;
      img[(h - 1) * w + x] = 8;
    }
    let mut cam = Camera::new();
    cam.blacklevels = [1024; 4];
    let thresh = dark_border_threshold(&cam);
    assert_eq!(thresh, 256);
    assert_eq!(detect_dark_borders(&img, w, h, 0), [4, 120, 0, 0]);
    assert_eq!(detect_dark_borders(&img, w, h, thresh), [5, 120, 7, 0]);
  }

  #[test]
  fn guards_against_all_dark_image() {
    let img = vec![0u16; 64 * 24];
    assert_eq!(detect_dark_borders(&img, 64, 24, 128), [0, 0, 0, 0]);
  }

  #[test]
  fn zero_blacklevel_uses_exact_zero_threshold() {
    let mut cam = Camera::new();
    cam.blacklevels = [0; 4];
    assert_eq!(dark_border_threshold(&cam), 0);
  }
}
