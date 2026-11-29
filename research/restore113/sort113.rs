use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let line=line.unwrap();
        let mut v:Vec<(usize,f32)>=line.split_whitespace().map(|s| {
            let (a,b)=s.split_once(':').unwrap();
            (a.parse().unwrap(),f32::from_bits(u32::from_str_radix(b,16).unwrap()))
        }).collect();
        // Identical finite-score comparator, source expansion sorts 9x9 always;
        // already sorted 15x15 input may skip (unstable sort preserves ordering on sorted input).
        v.sort_unstable_by(|a,b|b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        println!("{}",v.iter().map(|a|a.0.to_string()).collect::<Vec<_>>().join(" "));
    }
}
