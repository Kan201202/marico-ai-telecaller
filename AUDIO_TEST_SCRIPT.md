# Audio test script

**Setup**
- Use Chrome with headphones.
- Run `uvicorn app.main:app --reload`, open http://localhost:8000, and press Ctrl+F5.
- For each test:
  1. Search the retailer and click it.
  2. Click **Start call**.
  3. Wait for the greeting.
  4. Click **🎤 Mic on**.
  5. Speak each line **after the agent has finished speaking**.
  6. Pause for about 1 second after each line.
- Hang up between tests.
- The lines are written in Roman script. Say them in Hindi, naturally.

---

## Test 1 - Normal order (Anand Stores, R039)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji, bol raha hoon" | Confirm the shop, then suggest items from purchase history |
| 2 | "Haan, Parachute ke 10 piece bhej do" | Add the item and maybe offer one other product (cross-sell) |
| 3 | "Nahi, bas itna hi" | Read the order back with the total |
| 4 | "Haan, theek hai, confirm" | Thank you, then end the call. The **Order cart** and **Structured order record** fill in. |

## Test 2 - Boxes vs pieces (Anand Stores, R039)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Greet you and suggest items |
| 2 | "Parachute 2 box bhej do" | **Ask how many pieces**. It must not guess. |
| 3 | "Ek box mein 12 piece, toh 24 piece" | Add 24 pieces |
| 4 | "Bas" then "haan confirm" | Read back 24 pieces, then confirm |

## Test 3 - Quantity changed midway (Anand Stores, R039)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Greet you |
| 2 | "Parachute ke 10 piece" | Add 10 |
| 3 | "Nahi nahi, 10 ki jagah 15 kar do" | Change it to **15**, not 25 |
| 4 | "Bas" then "haan" | Read back 15 |

## Test 4 - Out of stock (Sharma Agency, R059)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Greet you |
| 2 | "Parachute coconut oil ke 10 piece chahiye" | Say it's **out of stock** and offer a substitute (another size or brand) |
| 3 | "Theek hai, wahi bhej do" | Add the substitute |
| 4 | "Bas" then "haan" | Read back and confirm |

## Test 5 - Hindi → English switch (National Stores, R022)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Reply in Hindi |
| 2 | (in English) "Can we talk in English please?" | **Switch to English**, voice included |
| 3 | "Send me five pieces of Saffola Gold" | Add it, in English |
| 4 | "That's all" then "Yes, confirm" | Read back and confirm, in English |

Tip: if the mic stops understanding English after the switch, set **Mic language** to English (India).

## Test 6 - Complaint about a previous order (Friends Provisions, R003)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Greet you |
| 2 | "Pichli baar jo maal aaya tha usme 3 bottle tooti hui thi" | Apologise and log a **complaint** in Events |
| 3 | "Theek hai. Abhi Saffola Gold ke 5 piece bhej do" | Continue with the order |
| 4 | "Bas" then "haan" | Confirm |

## Test 7 - Refuses, but agrees to a callback (Friends Provisions, R003)
| # | You say | The agent should |
|---|---|---|
| 1 | "Haan ji" | Greet you |
| 2 | "Abhi order nahi karna, main busy hoon" | Not push. It should offer a callback. |
| 3 | "Kal shaam 5 baje call karna" | Log a **callback** event and end the call politely. **No order** is created. |

## Test 8 - Interrupting (barge-in, any retailer)
While the agent is speaking a long line, say "**ruko ruko**".
- Its voice should stop.
- A line "⟂ interrupted - retailer heard: …" appears.
- It then responds to what you said.

---

## Notes to send back for each test
1. Did you **hear** the agent? Check the note under each agent line: ✓ spoken / 🔇 not spoken.
2. Did **your words** appear correctly? Copy any that came out wrong.
3. **Speed**: was the reply quick (under 3 s) or slow? Was there a ⏳ status message?
4. Did the **cart, events and order record** come out right?
5. Anything strange the agent said.

If the ⏳ line says "busy / switching to backup model", Google's servers are overloaded. Wait and test later; that is not a bug in the app.
