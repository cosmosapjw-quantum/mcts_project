use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let line=line.unwrap();
        let mut v:Vec<(u16,f32)>=line.split_whitespace().map(|s| {
            let (a,b)=s.split_once(':').unwrap();
            (a.parse().unwrap(),f32::from_bits(u32::from_str_radix(b,16).unwrap()))
        }).collect();
        if !v.windows(2).all(|s|s[0].1>=s[1].1) {
            v.sort_unstable_by(|a,b|b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        println!("{}",v.iter().map(|a|a.0.to_string()).collect::<Vec<_>>().join(" "));
    }
}
