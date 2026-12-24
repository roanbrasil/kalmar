use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::Field,
};
use serde_json::json;
use std::{error::Error, fs::File, path::Path};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Rows = Vec<Vec<String>>;

fn read(path: &Path) -> Result<(Vec<String>, Rows)> {
    let mut rows = Vec::new();
    let columns = match path.extension().and_then(|x| x.to_str()) {
        Some("csv") => {
            let mut file = csv::Reader::from_path(path)?;
            let names = file.headers()?.iter().map(str::to_owned).collect();
            for record in file.records().take(100001) {
                rows.push(record?.iter().map(str::to_owned).collect());
            }
            names
        }
        Some("parquet") => {
            let file = SerializedFileReader::new(File::open(path)?)?;
            let mut names = Vec::new();
            for row in file.get_row_iter(None)?.take(100001) {
                let row = row?;
                if names.is_empty() {
                    names = row
                        .get_column_iter()
                        .map(|(name, _)| name.clone())
                        .collect();
                }
                rows.push(
                    row.get_column_iter()
                        .map(|(_, f)| match f {
                            Field::Str(s) => s.clone(),
                            Field::Null => String::new(),
                            _ => f.to_string(),
                        })
                        .collect(),
                );
            }
            names
        }
        _ => return Err("Expected CSV or Parquet".into()),
    };
    if rows.is_empty() || rows.len() > 100000 || columns.len() > 256 {
        return Err("Expected 1–100000 rows and up to 256 columns".into());
    }
    Ok((columns, rows))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: kalmar-data FILE MODE COLUMN".into());
    }
    let (cols, rows) = read(Path::new(&args[1]))?;
    match args[2].as_str() {
        "column" => {
            let i = cols
                .iter()
                .position(|s| *s == args[3])
                .ok_or("Column not found")?;
            for row in rows {
                let v: f64 = row[i].parse()?;
                if !v.is_finite() {
                    return Err("Non-finite value".into());
                }
                println!("{v}");
            }
        }
        "table" => println!(
            "{}",
            json!({"columns":cols,"rows":rows.iter().take(500).collect::<Vec<_>>(),"total":rows.len()})
        ),
        "describe" => {
            println!("{} rows × {} columns", rows.len(), cols.len());
            for (i, name) in cols.iter().enumerate() {
                let missing = rows.iter().filter(|r| r[i].is_empty()).count();
                let values: Vec<f64> = rows
                    .iter()
                    .filter_map(|r| r[i].parse::<f64>().ok())
                    .filter(|x| x.is_finite())
                    .collect();
                print!("{name}: {missing} missing");
                if !values.is_empty() {
                    print!(
                        "  mean {:.3}  min {}  max {}",
                        values.iter().sum::<f64>() / values.len() as f64,
                        values.iter().copied().fold(f64::INFINITY, f64::min),
                        values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    );
                }
                println!();
            }
        }
        _ => return Err("Unknown operation".into()),
    }
    Ok(())
}
