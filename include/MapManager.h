#ifndef EDGE_SLAM_MAP_MANAGER_H
#define EDGE_SLAM_MAP_MANAGER_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <mutex>
#include <ConcurrentSet.h>
#include <ConcurrentMap.h>
#include <atomic>

#include <DBoW3.h>

namespace EdgeSLAM {
	class Map;
	class KeyFrameDB;
	class MapManager {
	public:
		MapManager(KeyFrameDB* pDB, DBoW3::Vocabulary* voc);
		MapManager(KeyFrameDB* pDB, DBoW3::Vocabulary* voc, int initKFid);
		virtual ~MapManager();
	public:
		void AddMap(std::string src, Map* pMap) {
			mapDeviceMaps.Update(src, pMap);
		}
		Map* GetMap(std::string src) {
			if (mapDeviceMaps.Count(src))
				return mapDeviceMaps.Get(src);
			return nullptr;
		}
		void EraseMap(std::string src) {
			if (mapDeviceMaps.Count(src))
				mapDeviceMaps.Erase(src);
		}
		Map* GetCurrentMap();
		int CountMaps() {
			return mspMaps.Size();
		}
		Map* CreateNewMap();
		void ChangeMap(Map* pMap);
		void SetMapBad(Map* pMap);
		void RemoveBadMaps();
		std::set<Map*> GetAllMaps() {
			return mspMaps.Get();
		}
	protected:
		ConcurrentMap<std::string, Map*> mapDeviceMaps;
		ConcurrentSet<Map*> mspMaps;
		ConcurrentSet<Map*> mspBadMaps;
		Map* mpCurrentMap;
		std::atomic<unsigned long int> mnLastInitKFidMap;

		DBoW3::Vocabulary* mpVoc;
		KeyFrameDB* mpKeyFrameDB;

		std::mutex mMutexAtlas;
	};
}

#endif