import { reviewMap } from './question-links.ts';
import { BLOCKS } from './course-content.ts';
import { PRACTICALS, type Practical } from './practicals.ts';
import type { RecordsByLesson, StudyRecord } from './studio';

const lookup = new Map(PRACTICALS.map((l) => [l.id, l]));
export const chapters = BLOCKS.map((block, index) => ({
  ...block,
  index,
  labs: block.lessons.map((id) => lookup.get(id)).filter((l): l is Practical => !!l),
}));
export const orderedLabs = chapters.flatMap((b) => b.labs);
export const chapterFor = (id?: string) => chapters.find((b) => b.id === id || b.lessons.includes(id ?? ''));
export const ordinal = (index: number) => String(index + 1).padStart(2, '0');
export const labNumber = (id: string) => ordinal(orderedLabs.findIndex((l) => l.id === id));

export function resumePoint(records: RecordsByLesson, maleOnly = false) {
  for (const block of chapters) {
    const waiting = block.labs.find((l) => (!maleOnly || l.sex === 'male') && records[l.id]?.score == null);
    if (!waiting) continue;
    if (block.labs[0] === waiting && records[waiting.id]?.step == null) return block.id;
    return waiting.id;
  }
  return chapters[0].id;
}

export function reviewIndex(lesson: Practical, qIndex: number) {
  const mapped = reviewMap[lesson.id]?.[qIndex];
  if (mapped) return mapped - 1;
  const question = lesson.questions[qIndex];
  if (question?.correctIds) {
    const matched = lesson.steps.findIndex((s) =>
      s.highlight.some((id) => question.correctIds?.includes(id)),
    );
    if (matched !== -1) return matched;
  }
  return Math.min(qIndex, lesson.steps.length - 1);
}

// Validate against the installed course before replacing any local progress.
// Older exports can be bare records or contain labs since removed.
export function parseProgressBackup(raw: unknown): RecordsByLesson | null {
  const object = (v: unknown): v is Record<string, unknown> =>
    !!v && typeof v === 'object' && !Array.isArray(v);
  if (!object(raw)) return null;
  if ('app' in raw && raw.app !== 'Anatomy-Studio') return null;
  if ('version' in raw && raw.version !== 1) return null;
  const source = 'records' in raw ? raw.records : raw;
  if (!object(source)) return null;
  const next: RecordsByLesson = {};
  for (const [key, value] of Object.entries(source)) {
    const lesson = lookup.get(key);
    if (!lesson && key !== 'mixed' && key !== 'mixed-male') continue;
    if (!object(value)) return null;
    const count =
      lesson?.questions.length ?? orderedLabs.filter((l) => key === 'mixed' || l.sex === 'male').length;
    const bounded = (v: unknown, max = Number.MAX_SAFE_INTEGER): v is number =>
      typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 && v <= max;
    const clean: StudyRecord = {};
    for (const field of [
      'score',
      'best',
      'total',
      'step',
      'round',
      'attempts',
      'streak',
      'lastStudy',
      'lastTest',
      'nextReview',
    ] as const) {
      const v = value[field];
      if (v === undefined) continue;
      if (!bounded(v)) return null;
      clean[field] = v;
    }
    if ('read' in value) {
      if (typeof value.read !== 'boolean') return null;
      clean.read = value.read;
    }
    if (clean.step != null && (!lesson || clean.step >= lesson.steps.length)) return null;
    if (clean.round != null && (lesson || clean.round >= 5)) return null;
    const total = clean.total ?? count;
    if (total === 0 || total > count || (clean.score ?? 0) > total || (clean.best ?? 0) > count) return null;
    if ('misses' in value) {
      const misses = value.misses;
      if (
        !Array.isArray(misses) ||
        !misses.every((m) => bounded(m, total - 1)) ||
        new Set(misses).size !== misses.length
      )
        return null;
      clean.misses = [...misses];
    }
    if (clean.score == null && clean.step == null && clean.lastStudy == null && clean.read == null)
      return null;
    next[key] = clean;
  }
  return Object.keys(next).length ? next : null;
}
