#ifndef SPEAKER_CORE_H
#define SPEAKER_CORE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* UTF-8 input; result is UTF-8 JSON. State is the opaque string in the prior result.
   Pass NULL for an empty state. A result containing "error" indicates failure.
   The caller owns the returned string and releases it with sa_free. */
char *sa_infer_json(const char *text, size_t text_size, const char *book, int chapter,
                    const char *prior_state, const void *model, size_t model_size);
char *sa_features_json(const char *text, size_t text_size, const char *book, int chapter,
                       const char *prior_state);
char *sa_features_lex_json(const char *text, size_t text_size, const char *book, int chapter,
                           const char *prior_state, const char *newline_delimited_lexicon);
void sa_free(char *result);
/* Training-only export of sequence features, present in builds with the sequence head. */
char *sa_sequence_features_json(const char *text, size_t text_size, const char *book, int chapter,
                                const char *prior_state, const void *model, size_t model_size);
#ifdef __cplusplus
}
#endif
#endif
