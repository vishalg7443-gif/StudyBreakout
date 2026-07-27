(() => {
	// Avoid noisy logs in production.
	const runAfterDomReady = (fn) => {
		if (document.readyState === 'loading') {
			document.addEventListener('DOMContentLoaded', fn, { once: true });
		} else {
			fn();
		}
	};

	const GAME = window.__GAME__;
	const RUN_ID = window.__RUN_ID__;

	const el = (id) => document.getElementById(id);
	const roomUi = el('room-ui');
	const roomActions = el('room-actions');
	const feedback = el('room-feedback');

	const state = {
		currentRoom: 0,
		score: 1000,
		wrongAttempts: 0,
		hintsUsed: 0,
		completedRooms: 0,
		rewards: 0,
		startTime: Date.now(),
		locked: false,
		submitted: new Set(),
		animations: {
			progress: new Set(),
			key: new Set(),
			nextUnlock: new Set(),
			exitDoor: false,
			escapeShown: false,
		},
		matching: {
			// Desktop drag/drop: leftIndex -> rightIndex (or null)
			leftToRight: [null, null, null, null],
			// Mobile dropdowns: leftIndex -> rightIndex (or null)
			mobileLeftToRight: [null, null, null, null],
		},
	};

	const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

	function animateOnce(set, key, fn) {
		if (set.has(key)) return;
		set.add(key);
		if (prefersReducedMotion) {
			fn(true);
			return;
		}
		fn(false);
	}

	function animateProgressLight(roomIndex) {
		const seg = document.querySelector(`#room-map .seg[data-room-index="${roomIndex}"]`);
		if (!seg) return;
		seg.classList.add('progress-anim');
		setTimeout(() => seg.classList.remove('progress-anim'), 900);
	}

	function animateKeyEnter() {
		const inv = el('rewards');
		if (!inv) return;
		inv.classList.add('key-anim');
		setTimeout(() => inv.classList.remove('key-anim'), 900);
	}

	function animateNextUnlock(nextRoomIndex) {
		const seg = document.querySelector(`#room-map .seg[data-room-index="${nextRoomIndex}"]`);
		if (!seg) return;
		seg.classList.add('unlock-anim');
		setTimeout(() => seg.classList.remove('unlock-anim'), 900);
	}

	function animateExitAndRedirect() {
		if (state.animations.exitDoor) return;
		state.animations.exitDoor = true;
		setExitUnlocked();
		if (prefersReducedMotion) {
			window.location.href = '/results';
			return;
		}
		const door = el('exit-door');
		door.classList.add('exit-anim');
		setTimeout(() => {
			door.classList.remove('exit-anim');
			if (!state.animations.escapeShown) {
				state.animations.escapeShown = true;
				door.textContent = '✅ Exit unlocked! You escaped.';
			}
			window.location.href = '/results';
		}, 900);
	}

	function showFeedback(msg, isError = false) {
		feedback.style.display = 'block';
		feedback.textContent = msg;
		feedback.style.borderColor = isError ? 'rgba(255, 80, 80, 0.35)' : 'rgba(255, 176, 32, 0.35)';
	}

	function clearFeedback() {
		feedback.style.display = 'none';
		feedback.textContent = '';
	}

	function formatTime(ms) {
		const s = Math.max(0, Math.floor(ms / 1000));
		const mm = String(Math.floor(s / 60)).padStart(2, '0');
		const ss = String(s % 60).padStart(2, '0');
		return `${mm}:${ss}`;
	}

	function renderProgress() {
		el('timer').textContent = formatTime(Date.now() - state.startTime);
		el('score').textContent = state.score;
		el('wrong-attempts').textContent = state.wrongAttempts;
		el('hints-used').textContent = state.hintsUsed;
		el('rewards').textContent = state.rewards;
	}

	function roomLocked(index) {
		// Prevent skipping rooms.
		return index > state.currentRoom;
	}

	function setExitUnlocked() {
		el('exit-locked').style.display = 'none';
		el('exit-door').style.display = 'block';
	}

	function normalizeText(s) {
		return (s || '')
			.toLowerCase()
			.replace(/\s+/g, ' ')
			.trim();
	}

	async function postJSON(url, body) {
		const res = await fetch(url, {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(body),
		});
		const data = await res.json().catch(() => ({}));
		if (!res.ok) {
			throw new Error(data.error || `Request failed (${res.status})`);
		}
		return data;
	}

	function currentRoomObj() {
		return GAME.rooms[state.currentRoom];
	}

	function renderRoom() {
		clearFeedback();
		const room = currentRoomObj();
		const idx = state.currentRoom;
		const type = room.type;

		// Reset per-room client-side state when re-rendering.
		if (type === 'matching') {
			state.matching.leftToRight = [null, null, null, null];
			state.matching.mobileLeftToRight = [null, null, null, null];
		}

		roomUi.innerHTML = '';
		roomActions.innerHTML = '';

		const title = room.title || `Room ${idx + 1}`;
		const topic = room.topic ? `<div class="help">Topic: ${room.topic}</div>` : '';
		const hint = room.conceptual_hint ? `<div class="help">Conceptual hint: ${room.conceptual_hint}</div>` : '';

		let html = `
			<div class="card small">
				<h3 class="pixel small">${title}</h3>
				${topic}
				${hint}
				<div style="margin-top: 10px;"><strong>Question:</strong> ${room.question || ''}</div>
			</div>
		`;

		if (type === 'multiple_choice') {
			html += `
				<div class="divider"></div>
				<div class="segmented" id="mc-options" role="radiogroup" aria-label="Multiple choice options">
					${(room.choices || []).map((c, i) => `
						<label class="seg mc-card" data-mc-index="${i}" tabindex="0" role="radio" aria-checked="false">
							<input type="radio" name="mc" value="${i}" class="mc-radio" />
							<span>${c}</span>
						</label>
					`).join('')}
				</div>
			`;
			roomActions.innerHTML = `
				<button class="btn-anim" id="btn-submit-answer" disabled style="opacity:0.55; cursor:not-allowed;">Submit Answer</button>
				<button class="btn-anim" id="btn-get-hint" style="margin-top:10px; background: linear-gradient(135deg, rgba(255,176,32,0.95), rgba(124,92,255,0.95));">Use Hint (-50)</button>
			`;
		} else if (type === 'evidence_selection') {
			html += `
				<div class="divider"></div>
				<div class="help">Pick the correct evidence card:</div>
				<div style="margin-top:10px; display:grid; gap:10px;" id="ev-options" role="radiogroup" aria-label="Evidence options">
					${(room.evidence_statements || []).map((c, i) => `
						<label class="seg ev-card" data-ev-index="${i}" tabindex="0" role="radio" aria-checked="false" style="justify-content:flex-start;">
							<input type="radio" name="ev" value="${i}" class="ev-radio" />
							<span>${c}</span>
						</label>
					`).join('')}
				</div>
			`;
			roomActions.innerHTML = `
				<button class="btn-anim" id="btn-submit-answer" disabled style="opacity:0.55; cursor:not-allowed;">Submit Evidence</button>
				<button class="btn-anim" id="btn-get-hint" style="margin-top:10px; background: linear-gradient(135deg, rgba(255,176,32,0.95), rgba(124,92,255,0.95));">Use Hint (-50)</button>
			`;
		} else if (type === 'matching') {
			// Drag/drop + mobile dropdowns.
			const pairs = room.matching_pairs || [];
			html += `
				<div class="divider"></div>
				<div class="help">Match the pairs (drag & drop on desktop, dropdown on mobile).</div>
				<div style="margin-top:12px; display:grid; grid-template-columns: 1fr 1fr; gap:14px;">
					<div>
						<div class="pixel small">Left</div>
						<div id="match-left" style="margin-top:10px; display:grid; gap:10px;">
							${pairs.map((p, i) => `
								<div class="seg" draggable="true" data-left-index="${i}" style="cursor:grab;">
									<span>${p[0] || p.left || ''}</span>
								</div>
							`).join('')}
						</div>
					</div>
					<div>
						<div class="pixel small">Right</div>
						<div id="match-right" style="margin-top:10px; display:grid; gap:10px;">
							${pairs.map((p, i) => `
								<div class="seg" data-right-index="${i}" style="min-height:44px;">
									<span>${p[1] || p.right || ''}</span>
								</div>
							`).join('')}
						</div>
					</div>
				</div>

				<div class="divider"></div>
				<div class="help">Mobile dropdown matching:</div>
				<div id="match-mobile" style="margin-top:10px; display:grid; gap:10px;">
					${pairs.map((p, i) => `
						<div class="field">
							<label>${p[0] || p.left || ''}</label>
							<select class="field" data-left-select="${i}">
								<option value="">Select match</option>
								${pairs.map((_, j) => `<option value="${j}">${pairs[j][1] || pairs[j].right || ''}</option>`).join('')}
							</select>
						</div>
					`).join('')}
				</div>
			`;
			roomActions.innerHTML = `
				<button class="btn-anim" id="btn-submit-answer">Submit Matching</button>
				<button class="btn-anim" id="btn-reset-matches" style="margin-top:10px; background: linear-gradient(135deg, rgba(80,160,255,0.95), rgba(124,92,255,0.95));">Reset Matches</button>
				<button class="btn-anim" id="btn-get-hint" style="margin-top:10px; background: linear-gradient(135deg, rgba(255,176,32,0.95), rgba(124,92,255,0.95));">Use Hint (-50)</button>
			`;
		} else if (type === 'short_answer') {
			html += `
				<div class="divider"></div>
				<div class="help">Retro terminal:</div>
				<div style="margin-top:10px;">
					<input id="short-answer" type="text" style="width:100%; padding:12px; border-radius:12px; background: rgba(0,0,0,0.25); border:1px solid rgba(255,255,255,0.12); color: var(--text);" placeholder="Type your answer..." />
				</div>
			`;
			roomActions.innerHTML = `
				<button class="btn-anim" id="btn-submit-answer">Submit Answer</button>
				<button class="btn-anim" id="btn-get-hint" style="margin-top:10px; background: linear-gradient(135deg, rgba(255,176,32,0.95), rgba(124,92,255,0.95));">Use Hint (-50)</button>
			`;
		}

		roomUi.innerHTML = html;

		// (No click diagnostics in production.)

		// Wire actions
		const btnSubmit = el('btn-submit-answer');
		const btnHint = el('btn-get-hint');

		// Multiple choice selection state
		if (type === 'multiple_choice') {
			state.selectedChoice = null;
			const optionCards = Array.from(document.querySelectorAll('#mc-options .mc-card'));
			const radios = Array.from(document.querySelectorAll('#mc-options input[name="mc"]'));

			function setSelectedByIndex(i) {
				state.selectedChoice = i === null || i === undefined ? null : Number(i);
					// selection state updated
				optionCards.forEach((card) => {
					const ci = Number(card.getAttribute('data-mc-index'));
					const checked = state.selectedChoice === ci;
					card.setAttribute('aria-checked', checked ? 'true' : 'false');
					card.classList.toggle('selected', checked);
					const r = card.querySelector('input[type="radio"]');
					if (r) r.checked = checked;
				});
				if (btnSubmit) {
					btnSubmit.disabled = state.selectedChoice === null;
					btnSubmit.style.opacity = state.selectedChoice === null ? '0.55' : '1';
					btnSubmit.style.cursor = state.selectedChoice === null ? 'not-allowed' : 'pointer';
				}
			}

			optionCards.forEach((card) => {
				card.addEventListener('click', (e) => {
					e.preventDefault();
					setSelectedByIndex(card.getAttribute('data-mc-index'));
				});
				card.addEventListener('keydown', (e) => {
					if (e.key === 'Enter' || e.key === ' ') {
						e.preventDefault();
						setSelectedByIndex(card.getAttribute('data-mc-index'));
					}
				});
			});

			radios.forEach((r) => {
				r.addEventListener('change', () => {
					if (r.checked) setSelectedByIndex(r.value);
				});
			});
		}

		// Evidence selection state
		if (type === 'evidence_selection') {
			state.selectedEvidence = null;
			const optionCards = Array.from(document.querySelectorAll('#ev-options .ev-card'));
			const radios = Array.from(document.querySelectorAll('#ev-options input[name="ev"]'));

			function setSelectedEvidenceByIndex(i) {
				state.selectedEvidence = i === null || i === undefined ? null : Number(i);
				// evidence selection state updated
				optionCards.forEach((card) => {
					const ci = Number(card.getAttribute('data-ev-index'));
					const checked = state.selectedEvidence === ci;
					card.setAttribute('aria-checked', checked ? 'true' : 'false');
					card.classList.toggle('selected', checked);
					const r = card.querySelector('input[type="radio"]');
					if (r) r.checked = checked;
				});
				if (btnSubmit) {
					btnSubmit.disabled = state.selectedEvidence === null;
					btnSubmit.style.opacity = state.selectedEvidence === null ? '0.55' : '1';
					btnSubmit.style.cursor = state.selectedEvidence === null ? 'not-allowed' : 'pointer';
				}
			}

			optionCards.forEach((card) => {
				card.addEventListener('click', (e) => {
					e.preventDefault();
					setSelectedEvidenceByIndex(card.getAttribute('data-ev-index'));
				});
				card.addEventListener('keydown', (e) => {
					if (e.key === 'Enter' || e.key === ' ') {
						e.preventDefault();
						setSelectedEvidenceByIndex(card.getAttribute('data-ev-index'));
					}
				});
			});

			radios.forEach((r) => {
				r.addEventListener('change', () => {
					if (r.checked) setSelectedEvidenceByIndex(r.value);
				});
			});
		}

		if (type === 'matching') {
			// Desktop drag/drop wiring.
			const leftNodes = Array.from(document.querySelectorAll('#match-left [data-left-index]'));
			const rightNodes = Array.from(document.querySelectorAll('#match-right [data-right-index]'));

			// Track which right indices are occupied.
			const occupiedRight = new Set();

			let draggingLeftIndex = null;

			leftNodes.forEach((node) => {
				node.addEventListener('dragstart', (e) => {
					draggingLeftIndex = Number(node.getAttribute('data-left-index'));
					e.dataTransfer.effectAllowed = 'move';
				});
			});

			rightNodes.forEach((node) => {
				node.addEventListener('dragover', (e) => {
					e.preventDefault();
					e.dataTransfer.dropEffect = 'move';
				});
				node.addEventListener('drop', (e) => {
					e.preventDefault();
					if (draggingLeftIndex === null) return;
					const rightIndex = Number(node.getAttribute('data-right-index'));

					// Prevent a term from appearing in multiple targets.
					// If this left term was previously placed, clear the old right.
					const prevRight = state.matching.leftToRight[draggingLeftIndex];
					if (prevRight !== null && prevRight !== undefined) {
						occupiedRight.delete(prevRight);
					}

					// If the target right is occupied by another left, clear that left.
					if (occupiedRight.has(rightIndex)) {
						for (let li = 0; li < state.matching.leftToRight.length; li++) {
							if (state.matching.leftToRight[li] === rightIndex) {
								state.matching.leftToRight[li] = null;
								break;
							}
						}
					}

					// Update mapping.
					state.matching.leftToRight[draggingLeftIndex] = rightIndex;
					occupiedRight.add(rightIndex);

					// Render: move the dragged node into the right slot.
					const leftNode = document.querySelector(`#match-left [data-left-index="${draggingLeftIndex}"]`);
					if (leftNode) {
						node.innerHTML = '';
						node.appendChild(leftNode);
					}
				});
			});

			// Reset matches button.
			const btnReset = document.getElementById('btn-reset-matches');
			if (btnReset) {
				btnReset.onclick = () => {
					state.matching.leftToRight = [null, null, null, null];
					state.matching.mobileLeftToRight = [null, null, null, null];
					occupiedRight.clear();
					// Re-render right slots with original right text.
					const pairsLocal = room.matching_pairs || [];
					rightNodes.forEach((node) => {
						const ri = Number(node.getAttribute('data-right-index'));
						node.innerHTML = `<span>${pairsLocal[ri][1] || pairsLocal[ri].right || ''}</span>`;
					});
					// Move all left terms back to left column.
					leftNodes.forEach((node) => {
						// no-op; nodes may have moved; rebuild by cloning from DOM is complex.
					});
					// Easiest: re-render the room.
					renderRoom();
				};
			}

			// Mobile dropdown wiring (same server validation).
			const selects = Array.from(document.querySelectorAll('select[data-left-select]'));
			selects.forEach((sel) => {
				sel.addEventListener('change', () => {
					const li = Number(sel.getAttribute('data-left-select'));
					const v = sel.value === '' ? null : Number(sel.value);
					state.matching.mobileLeftToRight[li] = v;
				});
			});
		}

		if (btnSubmit) {
			btnSubmit.onclick = async () => {
				if (state.locked) return;
				state.locked = true;
				try {
					// submit clicked
					const payload = { run_id: RUN_ID, room_index: state.currentRoom };
					if (type === 'multiple_choice') {
						if (state.selectedChoice === null || state.selectedChoice === undefined) throw new Error('Select an option.');
						payload.answer = room.choices[Number(state.selectedChoice)];
					} else if (type === 'evidence_selection') {
						if (state.selectedEvidence === null || state.selectedEvidence === undefined) throw new Error('Select exactly 1 evidence card.');
						payload.answer = room.evidence_statements[Number(state.selectedEvidence)];
					} else if (type === 'matching') {
						// Desktop mapping if fully assigned; otherwise use mobile dropdowns.
						const desktop = state.matching.leftToRight;
						const desktopComplete = desktop.every((v) => v !== null && v !== undefined);
						if (desktopComplete) {
							payload.answer = desktop.map((v) => Number(v));
						} else {
							const mobile = state.matching.mobileLeftToRight;
							const mobileComplete = mobile.every((v) => v !== null && v !== undefined);
							if (!mobileComplete) throw new Error('Complete all matching pairs.');
							payload.answer = mobile.map((v) => Number(v));
						}
					} else if (type === 'short_answer') {
						const v = el('short-answer').value;
						if (!v || !v.trim()) throw new Error('Enter an answer.');
						payload.answer = v;
					}

					const key = JSON.stringify(payload);
					if (state.submitted.has(key)) {
						throw new Error('Duplicate submission blocked.');
					}
					state.submitted.add(key);

					const data = await postJSON('/api/answer', payload);
					if (data.correct) {
						state.score = data.score;
						state.wrongAttempts = data.wrong_attempts;
						state.completedRooms = data.completed_rooms;
						state.rewards = data.collected_rewards;
						state.currentRoom = data.next_room_index;
						showFeedback(data.reason || 'Correct!', false);
						if (data.game_completed) {
							animateExitAndRedirect();
						} else {
							// Completion animations (run once per room).
							animateOnce(state.animations.progress, `p-${state.currentRoom}`, () => animateProgressLight(state.currentRoom));
							animateOnce(state.animations.key, `k-${state.currentRoom}`, () => animateKeyEnter());
							const nextRoom = Number(data.next_room_index);
							animateOnce(state.animations.nextUnlock, `u-${nextRoom}`, () => animateNextUnlock(nextRoom));
						}
						renderProgress();
						renderRoom();
					} else {
						state.score = data.score;
						state.wrongAttempts = data.wrong_attempts;
						showFeedback(data.reason || 'Incorrect.', true);
						renderProgress();
					}
				} finally {
					state.locked = false;
				}
			};
		}

		if (btnHint) {
			btnHint.onclick = async () => {
				if (state.locked) return;
				state.locked = true;
				try {
					// hint clicked
					const data = await postJSON('/api/hint', { run_id: RUN_ID, room_index: state.currentRoom });
					state.score = data.score;
					state.hintsUsed = data.hints_used;
					showFeedback(data.hint || 'Hint used.', false);
					if (data.level) {
						btnHint.textContent = `Hint ${data.level}/3 used`;
					}
					renderProgress();
				} finally {
					state.locked = false;
				}
			};
		}
	}

	async function pollArtStatus() {
		const statusEl = document.getElementById('artwork-status');
		const imgEl = document.getElementById('artwork-img');
		const overlayEl = document.getElementById('artwork-overlay');
		const retryWrap = document.getElementById('artwork-retry-wrap');
		const btnRetry = document.getElementById('btn-retry-art');
		if (!statusEl || !imgEl || !overlayEl) return;

		let attempts = 0;
		while (attempts < 120) {
			attempts += 1;
			try {
				const res = await fetch('/api/art-status?run_id=' + encodeURIComponent(RUN_ID));
				const data = await res.json().catch(() => ({}));
				if (!res.ok) throw new Error(data.error || 'art-status failed');
				const st = data.art_status;
				if (st === 'complete' && data.art_path) {
					imgEl.src = data.art_path;
					imgEl.style.display = 'block';
					overlayEl.style.display = 'none';
					return;
				}
				if (st === 'error') {
					statusEl.textContent = 'Artwork unavailable (game still works).';
					overlayEl.style.pointerEvents = 'none';
					if (retryWrap) retryWrap.style.display = 'block';
					if (btnRetry) {
						btnRetry.onclick = async () => {
							try {
								btnRetry.disabled = true;
								statusEl.textContent = 'Retrying artwork...';
								const res = await fetch('/api/retry-art', {
									method: 'POST',
									headers: { 'Content-Type': 'application/json' },
									body: JSON.stringify({ run_id: RUN_ID }),
								});
								const j = await res.json().catch(() => ({}));
									if (!res.ok) throw new Error(j.error || 'retry failed');
									overlayEl.style.display = 'flex';
									if (retryWrap) retryWrap.style.display = 'none';
									imgEl.style.display = 'none';
									pollArtStatus();
								} catch (e) {
										statusEl.textContent = 'Retry failed (game still works).';
									} finally {
										btnRetry.disabled = false;
									}
							};
					}
					return;
				}
				statusEl.textContent = st === 'processing' ? 'Generating artwork...' : 'Preparing artwork...';
			} catch (e) {
				statusEl.textContent = 'Artwork unavailable (game still works).';
				return;
			}
			await new Promise((r) => setTimeout(r, 1000));
		}
	}

	// Room map click (prevent skipping)
	document.querySelectorAll('#room-map .seg').forEach((node) => {
		node.onclick = () => {
			const idx = Number(node.getAttribute('data-room-index'));
			if (roomLocked(idx)) {
				showFeedback('You cannot skip rooms.', true);
				return;
			}
			state.currentRoom = idx;
			renderRoom();
		};
	});

	// Timer
	setInterval(() => {
		renderProgress();
	}, 500);

	// Init from server session state (or start fresh)
	async function init() {
		// loading game state
		const data = await postJSON('/api/gamestate', { run_id: RUN_ID });
		state.currentRoom = data.current_room;
		state.score = data.score;
		state.wrongAttempts = data.wrong_attempts;
		state.hintsUsed = data.hints_used;
		state.completedRooms = data.completed_rooms;
		state.rewards = data.collected_rewards;
		state.startTime = data.start_time_ms;
		renderProgress();
		// rendering room
		renderRoom();
	}

	const btnRestart = document.getElementById('btn-restart');
	if (btnRestart) {
		btnRestart.onclick = async () => {
			// restart clicked
			try {
				await postJSON('/restart-game', { run_id: RUN_ID });
				state.currentRoom = 0;
				state.score = 1000;
				state.wrongAttempts = 0;
				state.hintsUsed = 0;
				state.completedRooms = 0;
				state.rewards = 0;
				state.startTime = Date.now();
				state.submitted = new Set();
				clearFeedback();
				renderProgress();
				renderRoom();
			} catch (e) {
				showFeedback(e.message || 'Restart failed.', true);
			}
		};
	}

	runAfterDomReady(() => {
		init().catch((e) => {
			showFeedback(e.message || 'Failed to load game state.', true);
		});
		pollArtStatus();

		const btnHow = document.getElementById('btn-how-ai');
		const modal = document.getElementById('how-ai-modal');
		const btnClose = document.getElementById('btn-close-how-ai');
		if (btnHow && modal) {
			btnHow.onclick = () => {
				modal.style.display = 'flex';
			};
		}
		if (btnClose && modal) {
			btnClose.onclick = () => {
				modal.style.display = 'none';
			};
		}
	});
})();
