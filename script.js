(() => {
  "use strict";

  const GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search";
  const FORECAST_URL = "https://api.open-meteo.com/v1/forecast";
  const OPENAI_URL = "https://api.openai.com/v1/chat/completions";
  const OPENAI_MODEL = "gpt-4o-mini"; // 필요하면 다른 모델명으로 바꿀 수 있습니다.

  const form = document.getElementById("search-form");
  const input = document.getElementById("location-input");
  const searchBtn = document.getElementById("search-btn");
  const statusEl = document.getElementById("status");
  const candidatesEl = document.getElementById("candidates");
  const resultEl = document.getElementById("result");
  const locationNameEl = document.getElementById("location-name");
  const observedTimeEl = document.getElementById("observed-time");
  const temperatureEl = document.getElementById("temperature");
  const humidityEl = document.getElementById("humidity");
  const precipitationEl = document.getElementById("precipitation");
  const fashionSection = document.getElementById("fashion");
  const fashionForm = document.getElementById("fashion-form");
  const apiKeyInput = document.getElementById("api-key-input");
  const fashionBtn = document.getElementById("fashion-btn");
  const fashionStatusEl = document.getElementById("fashion-status");
  const fashionOutputEl = document.getElementById("fashion-output");

  // 요청이 겹칠 때 마지막 요청 결과만 화면에 반영하기 위한 카운터
  let requestId = 0;
  let fashionRequestId = 0;
  // 가장 최근에 조회한 날씨 (패션 추천에 사용)
  let lastWeather = null;

  function setStatus(message, isError = false) {
    statusEl.textContent = message;
    statusEl.classList.toggle("error", isError);
  }

  function clearCandidates() {
    candidatesEl.innerHTML = "";
    candidatesEl.hidden = true;
  }

  function hideResult() {
    resultEl.hidden = true;
    fashionSection.hidden = true;
    fashionRequestId++; // 진행 중인 패션 요청 무효화
    lastWeather = null;
    fashionOutputEl.hidden = true;
    fashionOutputEl.textContent = "";
    fashionStatusEl.textContent = "";
  }

  function setLoading(loading) {
    searchBtn.disabled = loading;
    searchBtn.textContent = loading ? "조회 중…" : "조회";
  }

  async function fetchJson(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    return response.json();
  }

  // 1) 위치 이름 → 좌표 후보 목록
  async function searchLocation(name) {
    const params = new URLSearchParams({
      name,
      count: "5",
      language: "ko",
      format: "json",
    });
    const data = await fetchJson(`${GEOCODING_URL}?${params}`);
    return data.results ?? [];
  }

  // 2) 좌표 → 현재 날씨
  async function fetchCurrentWeather(place) {
    const params = new URLSearchParams({
      latitude: String(place.latitude),
      longitude: String(place.longitude),
      current: "temperature_2m,relative_humidity_2m,precipitation",
      timezone: "auto",
    });
    const data = await fetchJson(`${FORECAST_URL}?${params}`);
    return data;
  }

  function formatPlaceName(place) {
    const parts = [place.name, place.admin1, place.country]
      .filter(Boolean)
      .filter((part, index, arr) => arr.indexOf(part) === index);
    return parts.join(", ");
  }

  function formatObservedTime(isoTime) {
    // Open-Meteo는 timezone=auto일 때 해당 지역 현지 시각을 "YYYY-MM-DDTHH:MM" 형식으로 반환
    const [date, time] = isoTime.split("T");
    return `${date.replace(/-/g, ".")} ${time} 기준 (현지 시각)`;
  }

  function renderWeather(place, data) {
    const current = data.current;
    const units = data.current_units;

    locationNameEl.textContent = formatPlaceName(place);
    observedTimeEl.textContent = formatObservedTime(current.time);
    temperatureEl.textContent = `${current.temperature_2m}${units.temperature_2m}`;
    humidityEl.textContent = `${current.relative_humidity_2m}${units.relative_humidity_2m}`;
    precipitationEl.textContent = `${current.precipitation} ${units.precipitation}`;

    lastWeather = {
      placeName: formatPlaceName(place),
      temperature: `${current.temperature_2m}${units.temperature_2m}`,
      humidity: `${current.relative_humidity_2m}${units.relative_humidity_2m}`,
      precipitation: `${current.precipitation} ${units.precipitation}`,
    };

    resultEl.hidden = false;
    fashionSection.hidden = false;
  }

  // OpenAI Chat Completions API로 날씨에 맞는 패션 추천 요청
  async function fetchFashionAdvice(apiKey, weather) {
    const userPrompt = [
      "현재 날씨 정보입니다.",
      `- 지역: ${weather.placeName}`,
      `- 기온: ${weather.temperature}`,
      `- 습도: ${weather.humidity}`,
      `- 강수량: ${weather.precipitation}`,
      "",
      "이 날씨에 맞는 옷차림을 추천해 주세요.",
      "상의, 하의, 아우터, 신발·액세서리, 우산 필요 여부를 항목별로 짧게 한국어로 답해 주세요.",
    ].join("\n");

    const response = await fetch(OPENAI_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: OPENAI_MODEL,
        messages: [
          { role: "system", content: "당신은 날씨에 맞춰 옷차림을 추천하는 패션 어드바이저입니다." },
          { role: "user", content: userPrompt },
        ],
        temperature: 0.7,
      }),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const message = data.error?.message || `HTTP ${response.status}`;
      throw new Error(message);
    }
    return data.choices?.[0]?.message?.content?.trim() ?? "";
  }

  fashionForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const apiKey = apiKeyInput.value.trim();
    if (!apiKey) {
      fashionStatusEl.textContent = "OpenAI API 키를 입력해 주세요.";
      fashionStatusEl.classList.add("error");
      apiKeyInput.focus();
      return;
    }
    if (!lastWeather) {
      fashionStatusEl.textContent = "먼저 날씨를 조회해 주세요.";
      fashionStatusEl.classList.add("error");
      return;
    }

    const currentId = ++fashionRequestId;
    fashionBtn.disabled = true;
    fashionBtn.textContent = "추천 받는 중…";
    fashionOutputEl.hidden = true;
    fashionStatusEl.classList.remove("error");
    fashionStatusEl.textContent = "ChatGPT에게 물어보는 중…";

    try {
      const advice = await fetchFashionAdvice(apiKey, lastWeather);
      if (currentId !== fashionRequestId) return;
      fashionOutputEl.textContent = advice || "추천 내용을 받지 못했어요.";
      fashionOutputEl.hidden = false;
      fashionStatusEl.textContent = "";
    } catch (error) {
      if (currentId !== fashionRequestId) return;
      console.error(error);
      fashionStatusEl.textContent = `패션 추천을 받지 못했어요: ${error.message}`;
      fashionStatusEl.classList.add("error");
    } finally {
      if (currentId === fashionRequestId) {
        fashionBtn.disabled = false;
        fashionBtn.textContent = "패션 추천 받기";
      }
    }
  });

  async function loadPlace(place) {
    const currentId = ++requestId;
    clearCandidates();
    hideResult();
    setLoading(true);
    setStatus("날씨 정보를 가져오는 중…");

    try {
      const data = await fetchCurrentWeather(place);
      if (currentId !== requestId) return; // 더 최신 요청이 있으면 무시
      renderWeather(place, data);
      setStatus("");
    } catch (error) {
      if (currentId !== requestId) return;
      console.error(error);
      setStatus("날씨 정보를 불러오지 못했어요. 잠시 후 다시 시도해 주세요.", true);
    } finally {
      if (currentId === requestId) setLoading(false);
    }
  }

  function renderCandidates(places) {
    candidatesEl.innerHTML = "";
    places.forEach((place) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = formatPlaceName(place);

      const sub = document.createElement("small");
      sub.textContent = `위도 ${place.latitude.toFixed(2)}, 경도 ${place.longitude.toFixed(2)}`;
      button.appendChild(sub);

      button.addEventListener("click", () => loadPlace(place));
      li.appendChild(button);
      candidatesEl.appendChild(li);
    });
    candidatesEl.hidden = false;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const query = input.value.trim();
    if (!query) {
      setStatus("위치를 입력해 주세요.", true);
      input.focus();
      return;
    }

    const currentId = ++requestId;
    clearCandidates();
    hideResult();
    setLoading(true);
    setStatus("위치를 찾는 중…");

    try {
      const places = await searchLocation(query);
      if (currentId !== requestId) return;

      if (places.length === 0) {
        setStatus("해당 위치를 찾지 못했어요. 다른 이름으로 입력해 보세요.", true);
        return;
      }

      if (places.length === 1) {
        // 후보가 하나뿐이면 바로 날씨 조회 (requestId 갱신은 loadPlace에서 처리)
        setLoading(false);
        await loadPlace(places[0]);
        return;
      }

      setStatus("여러 지역이 검색됐어요. 하나를 선택해 주세요.");
      renderCandidates(places);
    } catch (error) {
      if (currentId !== requestId) return;
      console.error(error);
      setStatus("위치를 검색하지 못했어요. 인터넷 연결을 확인해 주세요.", true);
    } finally {
      if (currentId === requestId) setLoading(false);
    }
  });
})();
