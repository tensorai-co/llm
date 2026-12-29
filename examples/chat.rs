//! Chat with a model in the terminal.
//!
//! `cargo run --release --features cuda,fetch --example chat -- <folder>`

use std::io::{BufRead, Write, stdin, stdout};

use llm::{Event, Message, Model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = std::env::args_os().nth(1).ok_or("which folder?")?;
    let model = Model::open(folder)?;
    let mut messages = Vec::new();
    print!("> ");
    stdout().flush()?;
    for line in stdin().lock().lines() {
        messages.push(Message::user(line?));
        let mut answer = Message::assistant("");
        let mut is_reasoning = false;
        for event in model.chat(&messages).stream()? {
            match event? {
                Event::Reasoning(text) => {
                    if !is_reasoning {
                        println!("[thinks]");
                    }
                    is_reasoning = true;
                    print!("{text}");
                }
                Event::Text(text) => {
                    if is_reasoning {
                        println!("\n[answers]");
                    }
                    is_reasoning = false;
                    print!("{text}");
                    answer.text += &text;
                }
                Event::Done(summary) => println!("\n[{} tokens]", summary.tokens),
                _ => (),
            }
            stdout().flush()?;
        }
        messages.push(answer);
        print!("> ");
        stdout().flush()?;
    }
    Ok(())
}
