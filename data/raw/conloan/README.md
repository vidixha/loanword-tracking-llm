# Vendored ConLoan data (French, German, Spanish)

Source: https://github.com/ZurichNLP/ConLoan (`datasets/{French,German,Spanish}.json`),
MIT licensed — see `CONLOAN_LICENSE`. Vendored 2026-07-14 from the `main` branch.

Citation: Ahmadi, S., Hess, M.D., Álvarez Mellado, E., et al. (2025).
*ConLoan: A Contrastive Multilingual Dataset for Evaluating Loanwords.*
ACL 2025, pp. 30070-30090.

Only the three Latin-script languages used by this study are vendored; see
task.md for the language-scope rationale. Known data quirk handled by our
parser: the `words_in_L_tags` / `words_in_N_tags` metadata dicts are
misaligned with the sentences for many German entries, so
`loanword_probe.data` parses `<L#>`/`<N#>` tag spans directly from the
annotated strings.
