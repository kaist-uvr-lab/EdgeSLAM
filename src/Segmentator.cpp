#include <Segmentator.h>
#include <SLAM.h>
#include <Frame.h>
#include <KeyFrame.h>
#include <ObjectFrame.h>
#include <MapPoint.h>
#include <User.h>
#include <MapPoint.h>
#include <Camera.h>
#include <Map.h>
#include <Visualizer.h>
#include <Plane.h>

#include <FeatureDetector.h>
#include <SearchPoints.h>
#include <Converter.h>
#include <Utils.h>

namespace EdgeSLAM {
	std::string Segmentator::strLabel = "wall,building,sky,floor,tree,ceiling,road,bed,windowpane,grass,cabinet,sidewalk,person,earth,door,table,mountain,plant,curtain,chair,car,water,painting,sofa,shelf,house,sea,mirror,rug,field,armchair,seat,fence,desk,rock,wardrobe,lamp,bathtub,railing,cushion,base,box,column,signboard,chest of drawers,counter,sand,sink,skyscraper,fireplace,refrigerator,grandstand,path,stairs,runway,case,pool table,pillow,screen door,stairway,river,bridge,bookcase,blind,coffee table,toilet,flower,book,hill,bench,countertop,stove,palm,kitchen island,computer,swivel chair,boat,bar,arcade machine,hovel,bus,towel,light,truck,tower,chandelier,awning,streetlight,booth,television,airplane,dirt track,apparel,pole,land,bannister,escalator,ottoman,bottle,buffet,poster,stage,van,ship,fountain,conveyer belt,canopy,washer,plaything,swimming pool,stool,barrel,basket,waterfall,tent,bag,minibike,cradle,oven,ball,food,step,tank,trade name,microwave,pot,animal,bicycle,lake,dishwasher,screen,blanket,sculpture,hood,sconce,vase,traffic light,tray,ashcan,fan,pier,crt screen,plate,monitor,bulletin board,shower,radiator,glass,clock,flag";
	std::string Segmentator::strYoloObjectLabel = "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush";
	std::vector<std::string> Segmentator::mvStrLabels;
	std::vector<std::string> Segmentator::mvStrObjectLabels;
	int Segmentator::mnMaxObjectLabel;
	ConcurrentMap<int, cv::Mat> Segmentator::SegmentedFrames;
	ConcurrentMap<int, Object*> Segmentator::ObjectPoints;
	std::vector<cv::Vec3b> Segmentator:: mvObjectLabelColors;
	std::set<MapPoint*> Segmentator::mspAllFloorPoints;
	std::set<MapPoint*> Segmentator::mspAllWallPoints;
	std::atomic<int> Segmentator::mnContentID = 0;
	
	Plane* Segmentator::floorPlane = nullptr;
	Plane* Segmentator::wallPlane1;
	Plane* Segmentator::wallPlane2;

	cv::Mat Segmentator::Lw1;
	cv::Mat Segmentator::Lw2;

	Segmentator::Segmentator() {

	}
	Segmentator::~Segmentator() {

	}
	Object::Object():mnLabel(0), mnCount(0){
		matLabels = cv::Mat::zeros(Segmentator::mnMaxObjectLabel, 1, CV_16UC1);
	}
	Object::~Object(){
	
	}
	void Object::Update(int nLabel){
		
		std::unique_lock<std::mutex> lock(mMutexObject);
		matLabels.at<ushort>(nLabel)++;
		if (mnLabel == nLabel) {
			mnCount++;
		}
		else {
			int count = matLabels.at<ushort>(nLabel);
			if (count > mnCount) {
				double minVal;
				double maxVal;
				int minIdx, maxIdx;
				cv::minMaxIdx(matLabels, &minVal, &maxVal, &minIdx, &maxIdx, cv::Mat());
				mnLabel = maxIdx;
				mnCount = matLabels.at<ushort>(maxIdx);
			}
		}
	}
	int Object::GetLabel(){
		std::unique_lock<std::mutex> lock(mMutexObject);
		return mnLabel;
		/*cv::Mat label;
		{
			std::unique_lock<std::mutex> lock(mMutexObject);
			label = matLabels.clone();
		}
		double minVal;
		double maxVal;
		int minIdx, maxIdx;
		cv::minMaxIdx(matLabels, &minVal, &maxVal, &minIdx, &maxIdx, cv::Mat());
		return maxIdx;*/
	}
	cv::Mat Object::GetLabels(){
		std::unique_lock<std::mutex> lock(mMutexObject);
		return matLabels.clone();
	}
	int Object::GetCount(int l){
		std::unique_lock<std::mutex> lock(mMutexObject);
		return matLabels.at<ushort>(l);
		/*cv::Mat label;
		{
			std::unique_lock<std::mutex> lock(mMutexObject);
			label = matLabels.clone();
		}
		return label.at<ushort>(l);*/
	}

	cv::Point2f CalcLinePoint2(float val, cv::Mat mLine, bool opt) {
		float x, y;
		if (opt) {
			x = 0.0;
			y = val;
			if (mLine.at<float>(0) != 0)
				x = (-mLine.at<float>(2) - mLine.at<float>(1)*y) / mLine.at<float>(0);
		}
		else {
			y = 0.0;
			x = val;
			if (mLine.at<float>(1) != 0)
				y = (-mLine.at<float>(2) - mLine.at<float>(0)*x) / mLine.at<float>(1);
		}

		return cv::Point2f(x, y);
	}

	cv::Mat Segmentator::CalcFlukerLine(cv::Mat P1, cv::Mat P2) {
		cv::Mat PLw1, Lw1, NLw1;
		PLw1 = P1*P2.t() - P2*P1.t();
		Lw1 = cv::Mat::zeros(6, 1, CV_32FC1);
		Lw1.at<float>(3) = PLw1.at<float>(2, 1);
		Lw1.at<float>(4) = PLw1.at<float>(0, 2);
		Lw1.at<float>(5) = PLw1.at<float>(1, 0);
		NLw1 = PLw1.col(3).rowRange(0, 3);
		NLw1.copyTo(Lw1.rowRange(0, 3));

		return Lw1;
	}
	cv::Mat Segmentator::LineProjection(cv::Mat R, cv::Mat t, cv::Mat Lw1, cv::Mat K, float& m) {
		cv::Mat T2 = cv::Mat::zeros(6, 6, CV_32FC1);
		R.copyTo(T2.rowRange(0, 3).colRange(0, 3));
		R.copyTo(T2.rowRange(3, 6).colRange(3, 6));
		cv::Mat tempSkew = cv::Mat::zeros(3, 3, CV_32FC1);
		tempSkew.at<float>(0, 1) = -t.at<float>(2);
		tempSkew.at<float>(1, 0) = t.at<float>(2);
		tempSkew.at<float>(0, 2) = t.at<float>(1);
		tempSkew.at<float>(2, 0) = -t.at<float>(1);
		tempSkew.at<float>(1, 2) = -t.at<float>(0);
		tempSkew.at<float>(2, 1) = t.at<float>(0);
		tempSkew *= R;
		tempSkew.copyTo(T2.rowRange(0, 3).colRange(3, 6));
		cv::Mat Lc = T2*Lw1;
		cv::Mat Nc = Lc.rowRange(0, 3);
		cv::Mat res = K*Nc;
		/*if (res.at<float>(0) < 0)
			res *= -1;
		if (res.at<float>(0) != 0)
			m = res.at<float>(1) / res.at<float>(0);
		else
			m = 9999.0;*/
		return res.clone();
	}

	bool Segmentator::ConnectedComponentLabeling(cv::Mat src, cv::Mat& dst, cv::Mat& stat, std::string strLabel){
		//dst = src.clone();
		cv::Mat img_labels, stats, centroids;
		int numOfLables = connectedComponentsWithStats(src, img_labels, stats, centroids, 8, CV_32S);

		if (numOfLables == 0)
			return false;

		int maxArea = 0;
		int maxIdx = 0;
		//라벨링 된 이미지에 각각 직사각형으로 둘러싸기 
		for (int j = 0; j < numOfLables; j++) {
			int area = stats.at<int>(j, cv::CC_STAT_AREA);
			if (area > maxArea) {
				maxArea = area;
				maxIdx = j;
			}
		}
		/*int left = stats.at<int>(maxIdx, CC_STAT_LEFT);
		int top = stats.at<int>(maxIdx, CC_STAT_TOP);
		int width = stats.at<int>(maxIdx, CC_STAT_WIDTH);
		int height = stats.at<int>(maxIdx, CC_STAT_HEIGHT);*/

		for (int j = 0; j < numOfLables; j++) {
			if (j == maxIdx)
				continue;
			int area = stats.at<int>(j, cv::CC_STAT_AREA);
			if (area < 400)
				continue;

			int left = stats.at<int>(j, cv::CC_STAT_LEFT);
			int top = stats.at<int>(j, cv::CC_STAT_TOP);
			int width = stats.at<int>(j, cv::CC_STAT_WIDTH);
			int height = stats.at<int>(j, cv::CC_STAT_HEIGHT);
			rectangle(dst, cv::Point(left, top), cv::Point(left + width, top + height), cv::Scalar(255, 255, 255));
			cv::putText(dst, strLabel, cv::Point(left, top-6), 1, 1.5, cv::Scalar::all(255));
		}
		stat = stats.row(maxIdx).clone();
		return true;
	}

	int prevID = -1;
	
	void Segmentator::Init() {
		cv::Mat colormap = cv::Mat::zeros(256, 3, CV_8UC1);
		cv::Mat ind = cv::Mat::zeros(256, 1, CV_8UC1);
		for (int i = 1; i < ind.rows; i++) {
			ind.at<uchar>(i) = i;
		}

		for (int i = 7; i >= 0; i--) {
			for (int j = 0; j < 3; j++) {
				cv::Mat tempCol = colormap.col(j);
				int a = pow(2, j);
				int b = pow(2, i);
				cv::Mat temp = ((ind / a) & 1) * b;
				tempCol |= temp;
				tempCol.copyTo(colormap.col(j));
			}
			ind /= 8;
		}

		for (int i = 0; i < colormap.rows; i++) {
			cv::Vec3b color = cv::Vec3b(colormap.at<uchar>(i, 0), colormap.at<uchar>(i, 1), colormap.at<uchar>(i, 2));
			mvObjectLabelColors.push_back(color);
		}
		mnMaxObjectLabel = mvObjectLabelColors.size();
		mvStrLabels = Utils::Split(strLabel,",");
		mvStrObjectLabels = Utils::Split(strYoloObjectLabel, ",");

	}
}
