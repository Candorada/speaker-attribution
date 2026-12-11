# Literary voice and pronoun models

The bundled description-owner model was trained using annotations from 61 books in LitBank. The version used was Git revision `3e50db0ffc033d7ccbb94f4d88f6b99210328ed8`. LitBank is credited to David Bamman and contributors and distributed under the Creative Commons Attribution 4.0 International license. The experiment converted publicly annotated narrative examples into features for a new classifier.

[LitBank source at the tested revision](https://github.com/dbamman/litbank/tree/3e50db0ffc033d7ccbb94f4d88f6b99210328ed8) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The same corpus supplied book-disjoint supervision for the chapter voice estimator, local pronoun ranker and scene pronoun ranker in `literary-voices.json`, `literary-pronouns.json` and `discourse-pronouns.json`. These resources contain fitted coefficients or decision trees.
