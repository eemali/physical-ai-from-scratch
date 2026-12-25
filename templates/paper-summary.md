# Paper title

| | |
| --- | --- |
| **Authors** | |
| **Year / venue** | |
| **Link** | [arXiv](https://arxiv.org/abs/XXXX.XXXXX) |
| **Code** | |
| **Date read** | YYYY-MM-DD |
| **Phase** | N |

## One-line summary

What the paper does, in one sentence.

## Problem

What gap or limitation does this paper address? Why did earlier approaches fall short?

## Key idea

The core insight in 2 to 3 sentences.

## Architecture

<!-- Mermaid labels are plain text on GitHub: no $$ math, no underscores, no HTML such as <sub>, and no combining accents (write "m, bias-corrected", not m̂). Use Unicode such as η, ᵀ, ², √, and explain anything else in the text below the diagram. -->

```mermaid
flowchart LR
    I[Inputs] --> E[Encoder] --> M[Core model] --> O[Outputs]
```

Explain each block: inputs, tensor shapes, what is frozen vs trained.

## Objective

$$
\mathcal{L} = \dots
$$

What each term means and why it is there.

## Training and data

- Data:
- Compute:
- Key hyperparameters:

## Results

| Benchmark | This paper | Previous best |
| --- | --- | --- |
| | | |

## Limitations

- 

## How it connects

- Builds on:
- Led to:

## Interview questions

<!-- Math rules for GitHub: inside answers, use $...$ inline and write a standalone equation on ONE line as $$...$$ (multi-line $$ and ```math blocks break here). Everywhere: never put a backslash before punctuation, because GitHub strips it; write \quad instead of \, or \; and \lbrace \rbrace instead of braces with backslashes. Don't glue inline math to a word or hyphen, keep math out of <summary> titles, and write } _ with a space (not }_) for a subscript after a closing brace, or GitHub may read two of them as italics. Never put a matrix environment such as bmatrix in inline math, because GitHub leaves it raw; write it as a one-line $$...$$ display instead. Inside a numbered list, indent a display equation, and any paragraph after it, by four spaces, or GitHub ends the list there and restarts the numbering. Write an optimum as ^\star, not ^*, because GitHub reads * as italics. Don't end a paragraph or table cell with text in curly braces outside math, because the site reads it as HTML attributes and hides it. -->

<details markdown="1">
<summary>Question 1</summary>

Answer.

</details>

<details markdown="1">
<summary>Question 2</summary>

Answer.

</details>
