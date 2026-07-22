#ifndef EDGE_SLAM_H
#define EDGE_SLAM_H
#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <DBoW3.h>
#include <ThreadPool.h>
#include <Evaluation.h>
#include <ConcurrentMap.h>
#include <ConcurrentSet.h>
#include <ConcurrentVector.h>
#include <atomic>

//#include <ORBVocabulary.h>

namespace EdgeSLAM {
	class Initializer;
	class Tracker;
	class FeatureTracker;
	class LocalMapper;
	class LoopCloser;
	class LoopCloserV3;
	class User;
	class Map;
	class MapManager;
	class KeyFrameDB;
	class Visualizer;

	class MapPoint;
	class ObjectBoundingBox;
	class ObjectNode;
	class Node;

	namespace Visualization {
		class VisObject;
	}

	class SLAM {
		
	public:
		SLAM();
		SLAM(ThreadPool::ThreadPool* _pool);
		virtual ~SLAM();
	public:
		void Init();
		void TrackOXR(int id, std::string user, double ts = 0.0);
		void Track(int id, std::string user, const cv::Mat& img, double ts = 0.0);
		void LoadVocabulary();
		void InitVisualizer(std::string user,std::string name, int w, int h, bool _bSave = false, int _inc = 20);
	public:
		ThreadPool::ThreadPool* pool;
		Initializer* mpInitializer;
		Tracker* mpTracker;  
		LocalMapper* mpLocalMapper;
		LoopCloser* mpLoopCloser;
		LoopCloserV3* mpLoopCloserV3;
		MapManager* mpMapManager;
		FeatureTracker* mpFeatureTracker;
		KeyFrameDB* mpKeyFrameDB;
		Visualizer* mpVisualizer;
		DBoW3::Vocabulary* mpDBoWVoc; 
		//ORBVocabulary* mpDBoWVoc;
	public:
		std::thread* mptVisualizer;
	private:

	/////Multi user and multi map
	public:
		void CreateMap(std::string name, int nq);
		void CreateUser(std::string _user, std::string _map, const cv::Mat& params, std::vector<bool> vbFlags);
		bool CheckMap(std::string str);
		bool CheckUser(std::string str);
		int  CountUser();
		void AddUser(std::string id, User* user);
		void RemoveUser(std::string id);
		User* GetUser(std::string id);
		std::vector<User*> GetAllUsersInMap(std::string map);
		void UpdateDeviceGyroSensor(std::string user, int id);
		void UpdateDevicePosition(std::string user, int id, double ts);
		void AddMap(std::string name, Map* pMap);
		Map* GetMap(std::string name);
		void RemoveMap(std::string name);

		void VisualizeMatchingImage(cv::Mat& res, const std::vector<std::pair<cv::Point2f, cv::Point2f>>& vecMatches, std::string name, int vid, cv::Scalar color = cv::Scalar(255, 255, 0));
		void VisualizeMatchingImage(cv::Mat& res, const cv::Mat& src1, const cv::Mat& src2, const std::vector<std::pair<cv::Point2f, cv::Point2f>>& vecMatches, std::string name, int vid, cv::Scalar color = cv::Scalar(255,255,0));
		void RegistVisualData(std::string mapName, std::string keyword, const cv::Mat& data);
		void VisualizeImage(std::string mapName, const cv::Mat& src, int vid);

		ConcurrentMap<std::string, User*> Users;
		ConcurrentMap<std::string, int> MapQuality;
		ConcurrentMap<std::string, std::vector<cv::Mat>> TemporalDatas;
		ConcurrentMap<std::string, std::map<int, cv::Mat>> TemporalDatas2;
		ConcurrentSet<ObjectNode*> GlobalObjectMap;
		ConcurrentMap<int, Node*> GlobalNodes;
		////로우 데이터 기록용
		ConcurrentVector<std::string>  EvaluationVirtualObjectLatency;
		ConcurrentVector<std::string>  EvaluationLatency;
		ConcurrentVector<std::string>  EvaluationTraffic;

		//Visualization Object
		ConcurrentMap<int, Visualization::VisObject*> mMapNDevices, mObjects;
		ConcurrentVector<cv::Mat> mVisDenseMP;
		ConcurrentVector<cv::Vec3b> mVisDenseColor;

	private:
		/*std::mutex mMutexUserList, mMutexMapList;
		std::map<std::string, User*> mmpConnectedUserList;
		std::map<std::string, Map*> mmpMapList;*/
	////Manage Visualize ID
	public:
		int GetConnectedDevice();
		void SetUserVisID(User* user);
		void UpdateUserVisID();
	private:
		std::mutex mMutexVisID;
		int mnVisID;
		std::map<User*, int> mapVisID;
		
	////Object Graph
	public:
		ConcurrentMap<EdgeSLAM::MapPoint*, std::set<EdgeSLAM::ObjectBoundingBox*>> GraphMapPointAndBoundingBox;
		ConcurrentMap<EdgeSLAM::MapPoint*, std::set<EdgeSLAM::ObjectNode*>> GraphMapPointAndObjectNode;
		ConcurrentMap<ObjectBoundingBox*, ObjectNode*> GraphBBoxAndObjectNode;
		std::atomic<int> mnNumLocalMapKFs;
	//////Save Data
	public:
		//ConcurrentMap<std::string, std::map<int, ProcessTime*>> ProcessingTime;
		//ConcurrentMap<std::string, std::map<int, Ratio*>> SuccessRatio;
		
		//std::map<int, std::vector<ProcessTime*>> ProcessTime;
		/*
		int nTotalTrack, nTotalReloc, nTotalMapping, nTotalSeg, nTotalDepth;
		float nAvgTrack, nAvgReloc, nAvgMapping,  nAvgSeg, nAvgDepth;
		float nStdDevTrack, nStdDevReloc, nStdDevMapping, nStdDevSeg, nStdDevDepth;
		float fSumTrack, fSumTrack2, fSumMapping, fSumMapping2, fSumReloc, fSumReloc2, fSumSeg, fSumSeg2, fSumDepth, fSumDepth2;
		void UpdateTrackingTime(float ts);
		void UpdateRelocTime(float ts);
		void UpdateMappingTime(float ts);
		*/
		//void InitProcessingTime();
		//void LoadProcessingTime();
		void Save(std::string path, ConcurrentVector<std::string>& data, std::string header);
		void SaveProcessingTime();
		void SaveTrajectory(std::string path, std::string mapname);
	
	private:
		std::mutex mMutexTrackingTime, mMutexRelocTime, mMutexMappingTime;
	};
}

#endif
