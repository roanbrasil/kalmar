//! Decoder-v4 request framing. The first request is always a full v3 packet.
//! Subsequent tags: 0 = full, 1..=128 = count only, 129 = configuration and prompt.
use super::decoder::{OUTPUT, PARAMS};
use std::io::{self, Read};
const MODEL: usize = PARAMS * 4;
const COUNT: usize = MODEL + 16;
const SIZE: usize = OUTPUT * 4;

pub fn encode(previous: &[u8], packet: &[u8], count: usize) -> Vec<u8> {
    if previous.is_empty() {
        return packet.to_vec();
    }
    if previous[..COUNT] == packet[..COUNT] && previous[COUNT + 4..] == packet[COUNT + 4..] {
        return vec![count as u8];
    }
    let (tag, start) = if previous[..MODEL] == packet[..MODEL] {
        (129, MODEL)
    } else {
        (0, 0)
    };
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&packet[start..]);
    bytes
}

pub fn read(input: &mut impl Read, previous: &[u8]) -> io::Result<Option<Vec<u8>>> {
    let mut tag = [0];
    if input.read(&mut tag)? == 0 {
        return Ok(None);
    }
    let mut packet = vec![0; SIZE];
    let start = if previous.is_empty() {
        packet[0] = tag[0];
        1
    } else {
        match tag[0] {
            0 => 0,
            1..=128 => {
                packet.copy_from_slice(previous);
                packet[COUNT..COUNT + 4].copy_from_slice(&(tag[0] as f32).to_le_bytes());
                SIZE
            }
            129 => {
                packet[..MODEL].copy_from_slice(&previous[..MODEL]);
                MODEL
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid decoder tag",
                ))
            }
        }
    };
    input.read_exact(&mut packet[start..])?;
    Ok(Some(packet))
}

#[test]
fn roundtrip() {
    let mut previous = Vec::new();
    let mut packet = vec![0; SIZE];
    for (count, index, size) in [
        (1, 0, SIZE),
        (128, 0, 1),
        (128, COUNT + 4, SIZE - MODEL + 1),
        (2, MODEL, SIZE - MODEL + 1),
        (16, 3, SIZE + 1),
    ] {
        packet[index] += u8::from(index != 0);
        packet[COUNT..COUNT + 4].copy_from_slice(&(count as f32).to_le_bytes());
        let bytes = encode(&previous, &packet, count);
        assert_eq!(bytes.len(), size);
        previous = read(&mut bytes.as_slice(), &previous).unwrap().unwrap();
        assert_eq!(previous, packet);
    }
    assert!(read(&mut &[130][..], &previous).is_err());
    assert!(read(&mut &[129, 1][..], &previous).is_err());
}
