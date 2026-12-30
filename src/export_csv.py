"""Xuất 5 bộ dữ liệu thực nghiệm (sinh theo seed cố định trong data.py) ra 6 tệp CSV mỗi bộ."""
import os, csv, sys
from data import suite

def export(I, d):
    os.makedirs(d, exist_ok=True)
    def w(n, h, rows):
        with open(f'{d}/{n}', 'w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerows([h] + rows)
    T = I.topics
    w('problems.csv', ['problem_id', 'topic_code', 'difficulty', 'review_min', 'base_hours'],
      [[I.pid[p], T[I.topic[p]], int(I.d[p]), int(I.r[p]), I.base[p]] for p in range(I.P)])
    w('prerequisites.csv', ['u_problem_id', 'v_problem_id'], [[I.pid[u], I.pid[v]] for u, v in I.E])
    w('students.csv', ['student_id'] + [f'skill_{k}' for k in T] + [f'budget_W{t+1}' for t in range(I.T)],
      [[f'HS{s+1:02d}'] + [int(x) for x in I.ell[s]] + [float(b) for b in I.B[s]] for s in range(I.S)])
    w('mastery.csv', ['student_id', 'problem_id'], [[f'HS{s+1:02d}', I.pid[p]] for s in range(I.S) for p in range(I.P) if I.h[s, p]])
    w('weeks_config.csv', ['week', 'R_minutes'], [[t + 1, int(I.R[t])] for t in range(I.T)])
    w('topics_config.csv', ['topic_code', 'q_k', 'w_k'], [[T[k], int(I.q[k]), float(I.w[k])] for k in range(I.K)])

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '../data'
    names = {'Small': 'small', 'Medium': 'medium', 'Real-7T': 'real_7t', 'Large': 'large', 'XLarge': 'xlarge'}
    for n, I in suite().items():
        export(I, f'{out}/{names[n]}'); print('Đã xuất', n, '->', f'{out}/{names[n]}')
