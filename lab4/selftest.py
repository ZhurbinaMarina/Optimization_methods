from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import Dynamics, DpSolver
from variant import Asset, Phase

FAILS = []

def check(num, title, inp, expected, actual, ok):
    print(f"Тест {num}. {title}")
    print(f"  вход:       {inp}")
    print(f"  ожидаемо:   {expected}")
    print(f"  фактически: {actual}")
    if not ok:
        FAILS.append(num)
    print()

def independent_brute(asset, cash, lot, floor, fee, phases, step=0):
    """
    Независимый полный перебор стратегий без использования методов Dynamics.
    Самостоятельно генерирует допустимые пакеты и рассчитывает ожидаемый прирост.
    """
    if step == len(phases):
        return 0.0

    moves = []
    # Покупки в пределах доступных денежных средств
    max_buy = int(cash // (lot * (1.0 + fee)))
    for v in range(max_buy + 1):
        moves.append(v)

    # Продажи только с сохранением минимального остатка
    max_sell = int(asset // lot)
    for v in range(1, max_sell + 1):
        if asset - v * lot >= floor:
            moves.append(-v)

    best = float("-inf")
    p_list = phases[step].p
    k_list = [row[0] for row in phases[step].k]

    for v in moves:
        if v >= 0:
            cost = v * lot * (1.0 + fee)
            c_after = cash - cost
            s_after = asset + v * lot
        else:
            revenue = (-v) * lot * (1.0 - fee)
            c_after = cash + revenue
            s_after = asset + v * lot

        exp_gain = 0.0
        for prob, mult in zip(p_list, k_list):
            s_next = s_after * mult
            c_next = c_after
            step_gain = (s_next + c_next) - (asset + cash)
            exp_gain += prob * (step_gain + independent_brute(s_next, c_next, lot, floor, fee, phases, step + 1))

        if exp_gain > best:
            best = exp_gain

    return best

def solve(assets, phases, start):
    solver = DpSolver(Dynamics(assets, phases, start))
    return solver.run(), solver

def case_brute_small():
    assets = (Asset("A", lot=100.0, floor=100.0, fee=0.10),)
    phases = (Phase(p=(0.6, 0.4), k=((1.5,), (0.5,))),
              Phase(p=(0.5, 0.5), k=((1.2,), (0.9,))))
    start = (100.0, 200.0)
    sol, _ = solve(assets, phases, start)
    bf = independent_brute(start[0], start[1], assets[0].lot, assets[0].floor, assets[0].fee, phases)
    ok = abs(sol.root - bf) < 1e-9 and abs(sol.root - 21.0) < 1e-9
    check(1, "Полный перебор всех политик на малом примере (2 этапа, 1 актив)",
          "старт (100; 200), лот 100, комиссия 10%, коэфф. 1.5/0.5 и 1.2/0.9",
          "ДП = перебор = 21.00 д.е. (ручной расчёт)",
          f"ДП = {sol.root:.2f}, перебор = {bf:.2f}", ok)

def case_zero_resource():
    assets = (Asset("A", lot=25.0, floor=0.0, fee=0.10),)
    phases = (Phase(p=(1.0,), k=((1.5,),)),)
    sol, _ = solve(assets, phases, (0.0, 0.0))
    ok = abs(sol.root) < 1e-9 and sol.paths[0].moves[0] == (0,)
    check(2, "Нулевой объём ресурса",
          "старт (0; 0), лот 25, комиссия 10%",
          "доход 0, единственная политика - без сделок",
          f"корень {sol.root:.2f}, первое управление {sol.paths[0].moves[0]}", ok)

def case_one_asset_zero_returns():
    assets = (Asset("A", lot=25.0, floor=0.0, fee=0.10),)
    phases = (Phase(p=(0.5, 0.5), k=((1.0,), (1.0,))),
              Phase(p=(0.5, 0.5), k=((1.0,), (1.0,))))
    sol, _ = solve(assets, phases, (50.0, 50.0))
    hold_first = sol.paths[0].moves[0] == (0,)
    ok = abs(sol.root) < 1e-9 and hold_first
    check(3, "Нулевые доходности всех активов",
          "старт (50; 50), лот 25, комиссия 10%, все коэффициенты 1.00",
          "любая сделка несёт комиссию, оптимум - доход 0 без сделок",
          f"корень {sol.root:.2f}, первое управление {sol.paths[0].moves[0]}", ok)

def case_multiple_optima():
    assets = (Asset("A", lot=50.0, floor=0.0, fee=0.0),
              Asset("B", lot=50.0, floor=0.0, fee=0.0))
    phases = (Phase(p=(1.0,), k=((1.1, 1.1),)),)
    sol, _ = solve(assets, phases, (0.0, 0.0, 100.0))
    ok = abs(sol.root - 10.0) < 1e-9 and sol.root_ties >= 2
    check(4, "Несколько оптимальных планов",
          "два одинаковых актива без комиссий, старт (0; 0; 100), рост 1.10",
          "покупки (2;0), (1;1) и (0;2) равноценны: корень 10.00, альтернатив >= 2",
          f"корень {sol.root:.2f}, альтернатив в корне {sol.root_ties}", ok)

def case_all_in_one_asset():
    assets = (Asset("A", lot=20.0, floor=0.0, fee=0.0),)
    phases = (Phase(p=(1.0,), k=((2.0,),)),)
    sol, solver = solve(assets, phases, (0.0, 60.0))
    first = sol.paths[0].moves[0]
    bf = independent_brute(0.0, 60.0, assets[0].lot, assets[0].floor, assets[0].fee, phases)
    ok = abs(sol.root - 60.0) < 1e-9 and first == (3,) and abs(bf - sol.root) < 1e-9
    check(5, "Весь ресурс - в один актив",
          "один актив лот 20 без комиссий, старт (0; 60), рост 2.00",
          "оптимум: купить все 3 пакета (весь ресурс), доход 60.00; ДП = перебор",
          f"корень {sol.root:.2f}, первое управление {first}", ok)

def case_bad_inputs():
    assets = (Asset("A", lot=25.0, floor=0.0, fee=0.10),)
    ok1, msg1 = True, ""
    try:
        Dynamics(assets, (Phase(p=(1.0,), k=((1.5,),)),), (-100.0, 50.0))
        ok1 = False
    except ValueError as err:
        msg1 = str(err)
    ok2, msg2 = True, ""
    try:
        Dynamics(assets, (Phase(p=(0.6, 0.4), k=((1.2,),)),), (50.0, 50.0))
        ok2 = False
    except ValueError as err:
        msg2 = str(err)
    ok3, msg3 = True, ""
    try:
        Dynamics(assets, (Phase(p=(0.5, 0.2), k=((1.2,), (0.9,))),), (50.0, 50.0))
        ok3 = False
    except ValueError as err:
        msg3 = str(err)
    ok = ok1 and ok2 and ok3
    check(6, "Некорректные входные данные",
          "отрицательный ресурс; строка коэффициентов короче списка ситуаций; вероятности с суммой 0.7",
          "три отказа с пояснением, расчёт не запускается",
          f"отказ 1: {msg1}; отказ 2: {msg2}; отказ 3: {msg3}", ok)

def case_floor_violation_on_sale():
    assets = (Asset("A", lot=25.0, floor=30.0, fee=0.04),)
    phases = (Phase(p=(1.0,), k=((1.0,),)),)
    dyn = Dynamics(assets, phases, (50.0, 100.0))
    U, _, _ = dyn.options(0, dyn.start)
    moves = [tuple(int(q) for q in u) for u in U]
    forbidden_present = any(m[0] < 0 for m in moves)
    ok = not forbidden_present
    check(7, "Проверка ограничения остатка при продаже",
          "актив 50 д.е., лот 25 д.е., минимум 30 д.е.; продажа оставляет 25 < 30",
          "продажа (-1) заблокирована и исключена из допустимых ходов",
          f"найденные ходы на продажу: {[m for m in moves if m[0] < 0]}", ok)

def main():
    print("Самопроверка: полный перебор и тесты по п. 8.3 методички\n")
    case_brute_small()
    case_zero_resource()
    case_one_asset_zero_returns()
    case_multiple_optima()
    case_all_in_one_asset()
    case_bad_inputs()
    case_floor_violation_on_sale()
    total = 7
    good = total - len(FAILS)
    print(f"Итог: пройдено {good}/{total}")
    if FAILS:
        print("Провалены тесты:", ", ".join(str(n) for n in FAILS))
        sys.exit(1)

if __name__ == "__main__":
    main()