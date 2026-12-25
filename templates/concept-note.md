# Concept name

**Phase:** N · **Related:** [link to other notes]

> [!NOTE]
> One-sentence definition: what this is and why it matters.

## Intuition

Explain it as you would to a colleague at a whiteboard, with no equations. Use an analogy if it helps.

## Math

$$
\hat{y} = f(\mathbf{x}; \theta)
$$

Define every symbol. Derive the important step rather than just stating the result.

## Diagram

<!-- Mermaid labels are plain text on GitHub: no $$ math, no underscores, no HTML such as <sub>, and no combining accents (write "m, bias-corrected", not m̂). Use Unicode such as η, ᵀ, ², √, and explain anything else in the text below the diagram. -->

```mermaid
flowchart TD
    A[Input] --> B[Step 1] --> C[Step 2] --> D[Output]
```

## Code

Minimal implementation or a link to it in `../code/`:

```python
import torch

def concept(x: torch.Tensor) -> torch.Tensor:
    ...
```

## Where it is used

- In which models or systems this shows up, and why

## Common pitfalls

> [!WARNING]
> Mistakes people make when implementing or explaining this.

- 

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

## References

- 
