// Compact uncased WordPiece tokenizer for ordinary English messages.
export function encode(text, vocab) {
  const words = text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase()
    .match(/[a-z0-9]+|[^a-z0-9\s]/gu) || [];
  const pieces = [];
  for (const word of words) {
    let start = 0;
    const wordIds = [];
    while (start < word.length && word.length <= 100) {
      let end = word.length;
      while (end > start) {
        const piece = (start ? "##" : "") + word.slice(start, end);
        if (vocab.has(piece)) {
          wordIds.push(vocab.get(piece));
          break;
        }
        end--;
      }
      if (start === end) break;
      start = end;
    }
    if (start === word.length) pieces.push(...wordIds);
    else pieces.push(vocab.get("[UNK]"));
  }
  const ids = [vocab.get("[CLS]"), ...pieces.slice(0, 46), vocab.get("[SEP]")];
  const mask = Array(48).fill(0).fill(1, 0, ids.length);
  while (ids.length < 48) ids.push(vocab.get("[PAD]"));
  return {ids, mask, clipped: pieces.length > 46};
}
